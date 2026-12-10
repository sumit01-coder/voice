import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


def clean_waveform(
    wav: torch.Tensor,
    sample_rate: int = 22050,
    target_peak: float = 0.85,
    fade_ms: float = 10.0,
) -> torch.Tensor:
    """Remove DC offset, suppress sub-60 Hz hum, apply smooth edge fades, and normalize."""
    squeeze_back = False
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
        squeeze_back = True

    # 1. Remove DC offset
    wav = wav - wav.mean(dim=-1, keepdim=True)

    # 2. Gentle zero-phase sub-60 Hz high-pass via FFT to remove DC/low-frequency buzz
    n_samples = wav.size(-1)
    if n_samples >= 64:
        spec = torch.fft.rfft(wav, dim=-1)
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / sample_rate, device=wav.device)
        hp_mask = torch.clamp((freqs - 45.0) / 35.0, min=0.0, max=1.0)
        wav = torch.fft.irfft(spec * hp_mask.unsqueeze(0), n=n_samples, dim=-1)

    # 3. Raised-cosine fade-in and fade-out to avoid boundary clicks
    fade_samples = min(int(sample_rate * (fade_ms / 1000.0)), n_samples // 4)
    if fade_samples > 1:
        ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, fade_samples, device=wav.device)))
        wav = wav.clone()
        wav[:, :fade_samples] = wav[:, :fade_samples] * ramp
        wav[:, -fade_samples:] = wav[:, -fade_samples:] * ramp.flip(0)

    wav = wav - wav.mean(dim=-1, keepdim=True)
    peak = wav.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    wav = (wav / peak) * target_peak
    wav = torch.clamp(wav, -1.0, 1.0)
    return wav.squeeze(0) if squeeze_back else wav


class ResBlock1D(nn.Module):
    """Multi-dilation 1D residual block (v4 compatible)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilations: Sequence[int] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for d in dilations:
            padding = (kernel_size * d - d) // 2
            self.convs.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=padding),
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=(kernel_size - 1) // 2),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = x + conv(x)
        return x


class NeuralVocoder(nn.Module):
    """HiFi-GAN-style 1D transposed-conv residual vocoder (v4 checkpoint compatible)."""

    def __init__(
        self,
        n_mels: int = 80,
        upsample_rates: Sequence[int] = (8, 8, 2, 2),
        upsample_initial_channel: int = 256,
        resblock_kernel_sizes: Sequence[int] = (3, 7),
        resblock_dilation_sizes: Sequence[Tuple[int, ...]] = ((1, 3, 5), (1, 3, 5)),
    ) -> None:
        super().__init__()
        self.conv_pre = nn.Conv1d(n_mels, upsample_initial_channel, kernel_size=7, padding=3)

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for rate in upsample_rates:
            next_ch = max(ch // 2, 16)
            kernel_size = rate * 2
            padding = rate // 2
            self.ups.append(
                nn.ConvTranspose1d(ch, next_ch, kernel_size=kernel_size, stride=rate, padding=padding)
            )
            blocks = nn.ModuleList(
                [
                    ResBlock1D(next_ch, kernel_size=k, dilations=d)
                    for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes)
                ]
            )
            self.resblocks.append(blocks)
            ch = next_ch

        self.conv_post = nn.Conv1d(ch, 1, kernel_size=7, padding=3)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Map Mel spectrogram [B, n_mels, T_mel] -> waveform [B, T_audio]."""
        x = self.conv_pre(mel)
        for up, blocks in zip(self.ups, self.resblocks):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = sum(block(x) for block in blocks) / len(blocks)
            x = xs
        x = F.leaky_relu(x, 0.1)
        x = torch.tanh(self.conv_post(x))
        return x.squeeze(1)


class ResBlockWN(nn.Module):
    """Weight-normalized multi-receptive-field residual block for HiFi-GAN v5."""

    def __init__(self, channels: int, kernel_size: int = 3, dilations: Sequence[int] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilations:
            pad1 = (kernel_size * d - d) // 2
            pad2 = (kernel_size - 1) // 2
            self.convs1.append(weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=pad1)))
            self.convs2.append(weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=pad2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x


class NeuralVocoderV5(nn.Module):
    """Buzz-free Upsample+Conv1d HiFi-GAN v5 vocoder (eliminates ConvTranspose1d aliasing)."""

    def __init__(
        self,
        n_mels: int = 80,
        upsample_rates: Sequence[int] = (8, 8, 2, 2),
        upsample_initial_channel: int = 512,
        resblock_kernel_sizes: Sequence[int] = (3, 7, 11),
        resblock_dilation_sizes: Sequence[Tuple[int, ...]] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ) -> None:
        super().__init__()
        self.upsample_rates = tuple(upsample_rates)
        self.conv_pre = weight_norm(nn.Conv1d(n_mels, upsample_initial_channel, kernel_size=7, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch = upsample_initial_channel
        for rate in upsample_rates:
            next_ch = max(ch // 2, 32)
            k = rate * 2 + 1
            self.ups.append(weight_norm(nn.Conv1d(ch, next_ch, kernel_size=k, padding=k // 2)))
            self.resblocks.append(
                nn.ModuleList(
                    [ResBlockWN(next_ch, kernel_size=rk, dilations=rd) for rk, rd in zip(resblock_kernel_sizes, resblock_dilation_sizes)]
                )
            )
            ch = next_ch

        self.conv_post = weight_norm(nn.Conv1d(ch, 1, kernel_size=7, padding=3))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Map Mel spectrogram [B, n_mels, T_mel] -> waveform [B, T_audio]."""
        x = self.conv_pre(mel)
        for rate, up, blocks in zip(self.upsample_rates, self.ups, self.resblocks):
            x = F.leaky_relu(x, 0.1)
            x = F.interpolate(x, scale_factor=float(rate), mode="nearest")
            x = up(x)
            x = sum(b(x) for b in blocks) / len(blocks)
        x = F.leaky_relu(x, 0.1)
        x = torch.tanh(self.conv_post(x))
        return x.squeeze(1)


def mel_to_waveform_griffin_lim(
    log_mel: torch.Tensor,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_iter: int = 60,
) -> torch.Tensor:
    """Invert log-Mel spectrogram [B, n_mels, T_mel] to waveform via Fast Griffin-Lim."""
    device = log_mel.device
    _, n_mels, _ = log_mel.shape
    n_freqs = n_fft // 2 + 1

    freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, device=device)
    mel_pts = torch.linspace(0.0, 2595.0 * math.log10(1.0 + (sample_rate / 2.0) / 700.0), n_mels + 2, device=device)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = torch.zeros(n_mels, n_freqs, device=device)
    for i in range(n_mels):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - lo) / (mid - lo + 1e-8)
        down = (hi - freqs) / (hi - mid + 1e-8)
        fb[i] = torch.clamp(torch.min(up, down), min=0.0)

    mel_power = torch.exp(torch.clamp(log_mel, min=-11.5, max=6.0))
    fb_inv = fb.t() / fb.t().sum(dim=1, keepdim=True).clamp(min=1e-6)
    spec_power = torch.clamp(torch.matmul(fb_inv.unsqueeze(0), mel_power), min=1e-8)
    mag = torch.sqrt(spec_power)  # [B, n_freqs, T_mel]

    window = torch.hann_window(n_fft, device=device)
    angles = torch.rand_like(mag) * (2.0 * math.pi) - math.pi
    prev_spec = None
    alpha = 0.99

    for _ in range(n_iter):
        complex_spec = mag * torch.exp(1j * angles)
        wav = torch.istft(complex_spec, n_fft=n_fft, hop_length=hop_length, window=window)
        stft = torch.stft(wav, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
        min_t = min(stft.size(-1), mag.size(-1))
        stft = stft[..., :min_t]
        mag = mag[..., :min_t]
        if prev_spec is not None:
            stft_mom = stft + alpha * (stft - prev_spec[..., :min_t])
            angles = torch.angle(stft_mom)
        else:
            angles = torch.angle(stft)
        prev_spec = stft

    complex_spec = mag * torch.exp(1j * angles)
    wav = torch.istft(complex_spec, n_fft=n_fft, hop_length=hop_length, window=window)
    return clean_waveform(wav, sample_rate=sample_rate, target_peak=0.85)

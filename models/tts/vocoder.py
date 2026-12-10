from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock1D(nn.Module):
    """Multi-dilation 1D residual block."""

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
    """HiFi-GAN-style 1D transposed-conv residual vocoder."""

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

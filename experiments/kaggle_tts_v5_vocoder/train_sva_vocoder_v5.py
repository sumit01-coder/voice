"""Kaggle GPU Training Script: SVA HiFi-GAN Vocoder v5 (Upsample+Conv1d, Zero Checkerboard Buzz, MR-STFT)."""
import glob
import math
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, Dataset


class ResBlockWN(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilations:
            pad1 = (kernel_size * d - d) // 2
            pad2 = (kernel_size - 1) // 2
            self.convs1.append(weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=pad1)))
            self.convs2.append(weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=pad2)))

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x


class NeuralVocoderV5(nn.Module):
    """Exact match to d:\\voice\\models\\tts\\vocoder.py NeuralVocoderV5."""

    def __init__(
        self,
        n_mels=80,
        upsample_rates=(8, 8, 2, 2),
        upsample_initial_channel=512,
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ):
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
                nn.ModuleList([ResBlockWN(next_ch, rk, rd) for rk, rd in zip(resblock_kernel_sizes, resblock_dilation_sizes)])
            )
            ch = next_ch
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, kernel_size=7, padding=3))

    def forward(self, mel):
        x = self.conv_pre(mel)
        for rate, up, blocks in zip(self.upsample_rates, self.ups, self.resblocks):
            x = F.leaky_relu(x, 0.1)
            x = F.interpolate(x, scale_factor=float(rate), mode="nearest")
            x = up(x)
            x = sum(b(x) for b in blocks) / len(blocks)
        x = F.leaky_relu(x, 0.1)
        return torch.tanh(self.conv_post(x)).squeeze(1)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(32, 128, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(256, 512, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(512, 512, (5, 1), 1, (2, 0))),
        ])
        self.post = weight_norm(nn.Conv2d(512, 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        B, C, T = x.shape
        if T % self.period != 0:
            pad = self.period - (T % self.period)
            x = F.pad(x, (0, pad), "reflect")
            T += pad
        x = x.view(B, C, T // self.period, self.period)
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class ScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(1, 64, 15, 1, 7)),
            weight_norm(nn.Conv1d(64, 128, 41, 4, 20, groups=4)),
            weight_norm(nn.Conv1d(128, 256, 41, 4, 20, groups=16)),
            weight_norm(nn.Conv1d(256, 512, 41, 4, 20, groups=16)),
            weight_norm(nn.Conv1d(512, 512, 5, 1, 2)),
        ])
        self.post = weight_norm(nn.Conv1d(512, 1, 3, 1, 1))

    def forward(self, x):
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpds = nn.ModuleList([PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11)])
        self.msds = nn.ModuleList([ScaleDiscriminator() for _ in range(3)])
        self.pools = nn.ModuleList([nn.AvgPool1d(4, 2, 2), nn.AvgPool1d(4, 2, 2)])

    def forward(self, y):
        y = y.unsqueeze(1)
        outs, fmaps = [], []
        for d in self.mpds:
            o, fm = d(y)
            outs.append(o); fmaps.append(fm)
        cur = y
        for i, d in enumerate(self.msds):
            if i > 0:
                cur = self.pools[i - 1](cur)
            o, fm = d(cur)
            outs.append(o); fmaps.append(fm)
        return outs, fmaps


class MelExtractor(nn.Module):
    """Exact sample-aligned Mel extractor (pad=384, center=False -> T_wav // 256 frames)."""

    def __init__(self, sr=22050, n_fft=1024, hop_length=256, n_mels=80):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pad = (n_fft - hop_length) // 2
        self.register_buffer("window", torch.hann_window(n_fft))
        freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
        mel_pts = torch.linspace(0, 2595 * math.log10(1 + (sr / 2) / 700), n_mels + 2)
        hz_pts = 700 * (10 ** (mel_pts / 2595) - 1)
        fb = torch.zeros(n_mels, len(freqs))
        for i in range(n_mels):
            lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
            fb[i] = torch.clamp(torch.min((freqs - lo) / (mid - lo + 1e-8), (hi - freqs) / (hi - mid + 1e-8)), min=0.0)
        self.register_buffer("fb", fb)

    def forward(self, wav):
        wav_p = F.pad(wav, (self.pad, self.pad), mode="reflect")
        stft = torch.stft(wav_p, self.n_fft, self.hop_length, window=self.window, center=False, return_complex=True)
        mel = torch.matmul(self.fb, stft.abs().pow(2.0))
        return torch.log(torch.clamp(mel, min=1e-5))


def multi_res_stft_loss(wav_f, wav_r):
    loss = 0.0
    for n_fft, hop, win in ((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)):
        w = torch.hann_window(win, device=wav_r.device)
        sf_f = torch.stft(wav_f, n_fft, hop, win_length=win, window=w, return_complex=True).abs()
        sf_r = torch.stft(wav_r, n_fft, hop, win_length=win, window=w, return_complex=True).abs()
        sc = torch.norm(sf_r - sf_f, p="fro") / (torch.norm(sf_r, p="fro") + 1e-6)
        mag = F.l1_loss(torch.log(sf_f + 1e-5), torch.log(sf_r + 1e-5))
        loss = loss + sc + mag
    return loss / 3.0


class AudioCropDataset(Dataset):
    def __init__(self, seg_len=16384):
        self.seg_len = seg_len
        self.wavs = sorted(glob.glob("/kaggle/input/**/wavs/*.wav", recursive=True))

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, idx):
        wav, _ = sf.read(self.wavs[idx], dtype="float32")
        if np.max(np.abs(wav)) > 1e-4:
            wav = wav / np.max(np.abs(wav)) * 0.9
        if len(wav) < self.seg_len:
            wav = np.pad(wav, (0, self.seg_len - len(wav)))
        else:
            start = random.randint(0, len(wav) - self.seg_len)
            wav = wav[start : start + self.seg_len]
        return torch.from_numpy(wav)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    ds = AudioCropDataset(seg_len=16384)
    print(f"Loaded {len(ds)} LJSpeech wav files.")
    loader = DataLoader(ds, batch_size=24, shuffle=True, num_workers=2, drop_last=True)

    mel_ext = MelExtractor().to(device)
    gen = NeuralVocoderV5().to(device)
    disc = Discriminator().to(device)
    print(f"NeuralVocoderV5 params: {sum(p.numel() for p in gen.parameters()):,}")

    epochs = 45
    opt_g = torch.optim.AdamW(gen.parameters(), lr=2e-4, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=epochs, eta_min=1e-5)

    for epoch in range(1, epochs + 1):
        gen.train(); disc.train()
        t0 = time.time()
        g_mel_tot, d_tot = 0.0, 0.0
        for wav in loader:
            wav = wav.to(device)
            with torch.no_grad():
                mel = mel_ext(wav)[:, :, :64]  # exact 16384 // 256 = 64 frames

            fake_wav = gen(mel)
            min_t = min(fake_wav.size(-1), wav.size(-1))
            wav_r = wav[:, :min_t]
            wav_f = fake_wav[:, :min_t]

            d_real, _ = disc(wav_r)
            d_fake, _ = disc(wav_f.detach())
            loss_d = sum(torch.mean((r - 1.0) ** 2) + torch.mean(f ** 2) for r, f in zip(d_real, d_fake))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

            d_real_f, fmap_r = disc(wav_r)
            d_fake_f, fmap_f = disc(wav_f)
            loss_adv = sum(torch.mean((f - 1.0) ** 2) for f in d_fake_f)
            loss_fm = sum(F.l1_loss(ff, fr.detach()) for fr_l, ff_l in zip(fmap_r, fmap_f) for fr, ff in zip(fr_l, ff_l))
            loss_mel = F.l1_loss(mel_ext(wav_f), mel_ext(wav_r))
            loss_stft = multi_res_stft_loss(wav_f, wav_r)
            loss_g = loss_adv + 2.0 * loss_fm + 45.0 * loss_mel + 2.5 * loss_stft

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt_g.step()

            g_mel_tot += loss_mel.item()
            d_tot += loss_d.item()

        sched_g.step()
        sched_d.step()
        print(f"Epoch {epoch:02d}/{epochs} ({time.time()-t0:.1f}s) | Mel L1: {g_mel_tot/len(loader):.4f} | D Loss: {d_tot/len(loader):.4f}")

    torch.save({"model_state_dict": gen.state_dict()}, "/kaggle/working/vocoder_v5.pt")
    print("Saved /kaggle/working/vocoder_v5.pt")


if __name__ == "__main__":
    main()

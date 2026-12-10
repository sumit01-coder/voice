"""Kaggle GPU Training Script: SVA-ASR v2 matching models/asr/SVAASRModel exactly on LibriSpeech 100h."""
import glob
import math
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

VOCAB = ["<blank>", " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["'"]
CHAR_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}


def text_to_ids(text: str):
    return [CHAR_TO_ID[ch] for ch in text.lower().strip() if ch in CHAR_TO_ID]


def build_mel_filterbank(sample_rate=16000, n_fft=400, n_mels=80):
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (fft_freqs - l) / (c - l + 1e-8) if c > l else np.zeros_like(fft_freqs)
        dn = (r - fft_freqs) / (r - c + 1e-8) if r > c else np.zeros_like(fft_freqs)
        fb[:, i] = np.maximum(0.0, np.minimum(up, dn))
    return torch.from_numpy(fb)


# Exact architecture matching d:\voice\audio\spectrogram.py & d:\voice\models\asr\
class MelSpectrogramExtractor(nn.Module):
    def __init__(self, sample_rate=16000, n_mels=80, n_fft=400, hop_length=160):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = n_fft
        self.log_offset = 1e-6
        self.register_buffer("window", torch.hann_window(self.win_length))
        self.register_buffer("mel_fb", build_mel_filterbank(sample_rate, n_fft, n_mels))

    def forward(self, waveform):
        stft = torch.stft(
            waveform, self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
            window=self.window, center=True, return_complex=True
        )
        mel = torch.matmul(stft.abs().pow(2.0).transpose(1, 2), self.mel_fb).transpose(1, 2)
        return torch.log(mel + self.log_offset)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class Conv2dSubsampling(nn.Module):
    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        sub_freq = ((n_mels + 1) // 2 + 1) // 2
        self.out_proj = nn.Linear(d_model * sub_freq, d_model)

    def forward(self, x, lengths=None):
        x = x.unsqueeze(1).transpose(2, 3)
        x = self.conv(x)
        b, c, t, f = x.size()
        x = self.out_proj(x.permute(0, 2, 1, 3).contiguous().view(b, t, c * f))
        if lengths is not None:
            lengths = ((lengths + 1) // 2 + 1) // 2
        return x, lengths


class AcousticEncoder(nn.Module):
    def __init__(self, n_mels=80, d_model=256, n_layers=4, n_heads=4, d_ff=1024, dropout=0.1):
        super().__init__()
        self.subsampling = Conv2dSubsampling(n_mels, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, lengths=None):
        x, out_lengths = self.subsampling(x, lengths)
        x = self.dropout(self.pos_enc(x))
        mask = None
        if out_lengths is not None:
            arange = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            mask = arange >= out_lengths.unsqueeze(1)
        return self.norm(self.encoder(x, src_key_padding_mask=mask)), out_lengths


class CTCDecoder(nn.Module):
    def __init__(self, d_model=256, vocab_size=29, blank_id=0):
        super().__init__()
        self.blank_id = blank_id
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return F.log_softmax(self.proj(x), dim=-1)


class SVAASRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blank_id = 0
        self.feature_extractor = MelSpectrogramExtractor()
        self.encoder = AcousticEncoder()
        self.decoder = CTCDecoder()

    def forward(self, waveforms, waveform_lengths=None, spec_aug=False):
        mel = self.feature_extractor(waveforms)
        if spec_aug and self.training:
            # SpecAugment: freq + time masking
            B, M, T = mel.shape
            for _ in range(2):
                f = random.randint(0, 12)
                f0 = random.randint(0, max(0, M - f))
                mel[:, f0 : f0 + f, :] = -10.0
                t = random.randint(0, min(25, T // 4))
                t0 = random.randint(0, max(0, T - t))
                mel[:, :, t0 : t0 + t] = -10.0
        frame_lens = waveform_lengths // 160 + 1 if waveform_lengths is not None else None
        enc, out_lens = self.encoder(mel, frame_lens)
        return self.decoder(enc), out_lens


class LibriFullDataset(Dataset):
    def __init__(self, max_items=28539):
        self.items = []
        for trans_path in sorted(glob.glob("/kaggle/input/**/*.trans.txt", recursive=True)):
            base_dir = os.path.dirname(trans_path)
            with open(trans_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(" ", 1)
                    if len(parts) != 2:
                        continue
                    utt_id, text = parts
                    ids = text_to_ids(text)
                    if not ids:
                        continue
                    flac_path = os.path.join(base_dir, f"{utt_id}.flac")
                    if os.path.exists(flac_path):
                        self.items.append((flac_path, ids))
                        if len(self.items) >= max_items:
                            return

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, ids = self.items[idx]
        wav, _ = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        if peak > 1e-4:
            wav = (wav / peak) * 0.9
        wav = wav[: 16000 * 12]
        return torch.from_numpy(wav), torch.tensor(ids, dtype=torch.long)


def collate_fn(batch):
    wavs, targets = zip(*batch)
    wav_lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    max_w = int(wav_lens.max().item())
    wav_pad = torch.zeros(len(wavs), max_w)
    for i, w in enumerate(wavs):
        wav_pad[i, : len(w)] = w
    target_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return wav_pad, wav_lens, torch.cat(targets), target_lens


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    ds = LibriFullDataset()
    print(f"Loaded {len(ds)} LibriSpeech utterances.")
    loader = DataLoader(ds, batch_size=24, shuffle=True, collate_fn=collate_fn, num_workers=2)

    model = SVAASRModel().to(device)
    print(f"SVAASRModel params: {sum(p.numel() for p in model.parameters()):,}")

    epochs = 20
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tot = 0.0
        for step, (wavs, wav_lens, targets, target_lens) in enumerate(loader):
            wavs, wav_lens = wavs.to(device), wav_lens.to(device)
            targets, target_lens = targets.to(device), target_lens.to(device)
            log_probs, out_lens = model(wavs, wav_lens, spec_aug=True)
            loss = ctc(log_probs.transpose(0, 1), targets, out_lens, target_lens)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tot += loss.item()
        scheduler.step()
        print(f"Epoch {epoch:02d}/{epochs} ({time.time()-t0:.1f}s) | CTC Loss: {tot/len(loader):.4f}")

    torch.save({"model_state_dict": model.state_dict(), "epoch": epochs}, "/kaggle/working/asr.pt")
    print("Saved /kaggle/working/asr.pt")


if __name__ == "__main__":
    main()

"""Kaggle GPU Training Script for SVA-ASR (LibriSpeech English)."""
import glob
import math
import os
import time

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

VOCAB = ["<blank>", "<space>", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
CHAR_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}


def text_to_ids(text: str):
    ids = []
    for ch in text.lower().strip():
        if ch == " ":
            ids.append(CHAR_TO_ID["<space>"])
        elif ch in CHAR_TO_ID:
            ids.append(CHAR_TO_ID[ch])
    return ids


class MelExtractor(nn.Module):
    def __init__(self, sr=16000, n_fft=400, hop_length=160, n_mels=80):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))
        freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
        mel_pts = torch.linspace(0, 2595 * math.log10(1 + (sr / 2) / 700), n_mels + 2)
        hz_pts = 700 * (10 ** (mel_pts / 2595) - 1)
        fb = torch.zeros(n_mels, len(freqs))
        for i in range(n_mels):
            lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
            up = (freqs - lo) / (mid - lo + 1e-8)
            down = (hi - freqs) / (hi - mid + 1e-8)
            fb[i] = torch.clamp(torch.min(up, down), min=0.0)
        self.register_buffer("fb", fb)

    def forward(self, wav):
        stft = torch.stft(wav, self.n_fft, self.hop_length, window=self.window, return_complex=True)
        power = stft.abs().pow(2.0)
        mel = torch.matmul(self.fb, power)
        return torch.log(torch.clamp(mel, min=1e-5))


class SVAASRModel(nn.Module):
    def __init__(self, n_mels=80, d_model=256, n_heads=4, n_layers=4, vocab_size=len(VOCAB)):
        super().__init__()
        self.sub = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(64 * (n_mels // 4), d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=1024, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, mel):
        # mel: [B, n_mels, T]
        x = self.sub(mel.unsqueeze(1))  # [B, 64, n_mels//4, T//4]
        B, C, M, T = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(B, T, C * M)
        x = self.encoder(self.proj(x))
        return F.log_softmax(self.head(x), dim=-1)


class LibriDataset(Dataset):
    def __init__(self, max_items=4000):
        self.items = []
        for trans_path in sorted(glob.glob("/kaggle/input/**/*.trans.txt", recursive=True)):
            base_dir = os.path.dirname(trans_path)
            with open(trans_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(" ", 1)
                    if len(parts) != 2:
                        continue
                    utt_id, text = parts
                    flac_path = os.path.join(base_dir, f"{utt_id}.flac")
                    if os.path.exists(flac_path):
                        self.items.append((flac_path, text))
                        if len(self.items) >= max_items:
                            return

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, text = self.items[idx]
        wav, _ = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav[: 16000 * 8]  # cap at 8s for fast batching
        return torch.from_numpy(wav), torch.tensor(text_to_ids(text), dtype=torch.long)


def collate_fn(batch):
    wavs, targets = zip(*batch)
    max_w = max(len(w) for w in wavs)
    wav_pad = torch.zeros(len(wavs), max_w)
    for i, w in enumerate(wavs):
        wav_pad[i, : len(w)] = w
    target_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_cat = torch.cat(targets)
    return wav_pad, targets_cat, target_lens


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    ds = LibriDataset(max_items=4000)
    print(f"Loaded {len(ds)} LibriSpeech utterances.")
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=2)

    mel_ext = MelExtractor().to(device)
    model = SVAASRModel().to(device)
    print(f"SVA-ASR parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(1, 4):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for step, (wavs, targets, target_lens) in enumerate(loader):
            wavs, targets, target_lens = wavs.to(device), targets.to(device), target_lens.to(device)
            with torch.no_grad():
                mel = mel_ext(wavs)
            log_probs = model(mel).transpose(0, 1)  # [T, B, V]
            input_lens = torch.full((wavs.size(0),), log_probs.size(0), dtype=torch.long, device=device)
            loss = ctc(log_probs, targets, input_lens, target_lens)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if (step + 1) % 50 == 0:
                print(f"Epoch {epoch} | Step {step+1}/{len(loader)} | CTC Loss {total_loss/(step+1):.4f}")
        print(f"Epoch {epoch} done in {time.time()-t0:.1f}s | Avg Loss: {total_loss/max(1, len(loader)):.4f}")

    torch.save({"model_state_dict": model.state_dict()}, "/kaggle/working/asr.pt")
    print("Saved /kaggle/working/asr.pt")


if __name__ == "__main__":
    main()

"""Kaggle GPU Training Script for SVA-TTS (LJSpeech English)."""
import csv
import glob
import math
import os
import time

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

VOCAB = ["<pad>", "<unk>", " ", ".", ",", "!", "?", "'", "-"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
CHAR_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}


def encode_text(text: str, max_len: int = 128):
    ids = [CHAR_TO_ID.get(ch, 1) for ch in text.lower().strip()[:max_len]]
    return ids


class MelExtractor(nn.Module):
    def __init__(self, sr=22050, n_fft=1024, hop_length=256, n_mels=80):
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
        mel = torch.matmul(self.fb, stft.abs().pow(2.0))
        return torch.log(torch.clamp(mel, min=1e-5))


class SVATTSModel(nn.Module):
    def __init__(self, vocab_size=len(VOCAB), d_model=256, n_mels=80):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=1024, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.mel_proj = nn.Linear(d_model, n_mels)

    def forward(self, text_ids, target_mel_len: int):
        x = self.encoder(self.emb(text_ids))  # [B, T_text, D]
        x = x.transpose(1, 2)  # [B, D, T_text]
        x = F.interpolate(x, size=target_mel_len, mode="linear", align_corners=False)
        return self.mel_proj(x.transpose(1, 2)).transpose(1, 2)  # [B, n_mels, T_mel]


class LJSpeechDataset(Dataset):
    def __init__(self, max_items=3000):
        self.items = []
        meta_files = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)
        if not meta_files:
            return
        meta_path = meta_files[0]
        wav_dir = os.path.join(os.path.dirname(meta_path), "wavs")
        with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if len(row) < 2:
                    continue
                wav_path = os.path.join(wav_dir, f"{row[0]}.wav")
                if os.path.exists(wav_path):
                    self.items.append((wav_path, row[1]))
                    if len(self.items) >= max_items:
                        return

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, text = self.items[idx]
        wav, _ = sf.read(path, dtype="float32")
        wav = wav[: 22050 * 6]  # cap at 6s
        return torch.tensor(encode_text(text), dtype=torch.long), torch.from_numpy(wav)


def collate_fn(batch):
    texts, wavs = zip(*batch)
    max_t = max(len(t) for t in texts)
    max_w = max(len(w) for w in wavs)
    t_pad = torch.zeros(len(texts), max_t, dtype=torch.long)
    w_pad = torch.zeros(len(wavs), max_w)
    for i, (t, w) in enumerate(zip(texts, wavs)):
        t_pad[i, : len(t)] = t
        w_pad[i, : len(w)] = w
    return t_pad, w_pad


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    ds = LJSpeechDataset(max_items=3000)
    print(f"Loaded {len(ds)} LJSpeech clips.")
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=2)

    mel_ext = MelExtractor().to(device)
    model = SVATTSModel().to(device)
    print(f"SVA-TTS parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for epoch in range(1, 4):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for step, (texts, wavs) in enumerate(loader):
            texts, wavs = texts.to(device), wavs.to(device)
            with torch.no_grad():
                target_mel = mel_ext(wavs)
            pred_mel = model(texts, target_mel.size(-1))
            loss = F.l1_loss(pred_mel, target_mel)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if (step + 1) % 50 == 0:
                print(f"Epoch {epoch} | Step {step+1}/{len(loader)} | Mel L1 Loss {total_loss/(step+1):.4f}")
        print(f"Epoch {epoch} done in {time.time()-t0:.1f}s | Avg Loss: {total_loss/max(1, len(loader)):.4f}")

    torch.save({"model_state_dict": model.state_dict()}, "/kaggle/working/tts.pt")
    print("Saved /kaggle/working/tts.pt")


if __name__ == "__main__":
    main()

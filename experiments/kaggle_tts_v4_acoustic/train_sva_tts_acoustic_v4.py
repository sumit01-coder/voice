"""Kaggle GPU Training Script: SVA-TTS Acoustic v4 (Full 13,100 LJSpeech normalized clips, 45 epochs)."""
import csv
import glob
import math
import os
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DEFAULT_VOCAB = list(" abcdefghijklmnopqrstuvwxyz.,!?'-")


def build_vocab_map(vocab=DEFAULT_VOCAB):
    v = {"<pad>": 0, "<unk>": 1}
    for ch in vocab:
        if ch not in v:
            v[ch] = len(v)
    return v


def encode_text(text: str, vocab_map: dict):
    return [vocab_map.get(ch, 1) for ch in text.lower().strip()]


def trim_silence_np(wav: np.ndarray, threshold: float = 0.015) -> np.ndarray:
    idx = np.where(np.abs(wav) > threshold)[0]
    if len(idx) == 0:
        return wav
    start = max(0, int(idx[0]) - 2205)
    end = min(len(wav), int(idx[-1]) + 2205)
    return wav[start:end]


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
            fb[i] = torch.clamp(torch.min((freqs - lo) / (mid - lo + 1e-8), (hi - freqs) / (hi - mid + 1e-8)), min=0.0)
        self.register_buffer("fb", fb)

    def forward(self, wav):
        stft = torch.stft(wav, self.n_fft, self.hop_length, window=self.window, return_complex=True)
        mel = torch.matmul(self.fb, stft.abs().pow(2.0))
        return torch.log(torch.clamp(mel, min=1e-5))


class AttentionTTSModel(nn.Module):
    def __init__(self, vocab_size, n_mels=80, enc_dim=256, dec_dim=512, prenet_dim=128, attn_dim=128, reduction_factor=2):
        super().__init__()
        self.n_mels = n_mels
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.r = reduction_factor
        self.register_buffer("mel_mean", torch.tensor(-5.5))
        self.register_buffer("mel_std", torch.tensor(2.5))

        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.enc_convs = nn.Sequential(
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.2),
        )
        self.enc_lstm = nn.LSTM(enc_dim, enc_dim // 2, batch_first=True, bidirectional=True)
        self.prenet = nn.Sequential(
            nn.Linear(n_mels, prenet_dim), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(prenet_dim, prenet_dim), nn.ReLU(), nn.Dropout(0.5),
        )
        self.q_proj = nn.Linear(dec_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(enc_dim, attn_dim, bias=False)
        self.loc_conv = nn.Conv1d(2, 32, kernel_size=31, padding=15, bias=False)
        self.loc_proj = nn.Linear(32, attn_dim, bias=False)
        self.v_proj = nn.Linear(attn_dim, 1, bias=False)

        self.attn_rnn = nn.LSTMCell(prenet_dim + enc_dim, dec_dim)
        self.dec_rnn = nn.LSTMCell(dec_dim + enc_dim, dec_dim)
        self.mel_proj = nn.Linear(dec_dim + enc_dim, n_mels * self.r)
        self.stop_proj = nn.Linear(dec_dim + enc_dim, 1)
        self.postnet = nn.Sequential(
            nn.Conv1d(n_mels, 256, 5, padding=2), nn.BatchNorm1d(256), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(256, 256, 5, padding=2), nn.BatchNorm1d(256), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(256, 256, 5, padding=2), nn.BatchNorm1d(256), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(256, n_mels, 5, padding=2),
        )

    def forward(self, token_ids, target_mel):
        B, _, T_mel = target_mel.shape
        T_text = token_ids.size(1)
        x = self.enc_convs(self.emb(token_ids).transpose(1, 2)).transpose(1, 2)
        enc_out, _ = self.enc_lstm(x)
        processed_k = self.k_proj(enc_out)
        text_mask = token_ids.eq(0)

        n_steps = T_mel // self.r
        h_attn = enc_out.new_zeros(B, self.dec_dim)
        c_attn = enc_out.new_zeros(B, self.dec_dim)
        h_dec = enc_out.new_zeros(B, self.dec_dim)
        c_dec = enc_out.new_zeros(B, self.dec_dim)
        attn_w = enc_out.new_zeros(B, T_text)
        attn_cum = enc_out.new_zeros(B, T_text)
        ctx = enc_out.new_zeros(B, self.enc_dim)
        prev_frame = enc_out.new_zeros(B, self.n_mels)

        mel_outs, stop_outs, attn_hist = [], [], []
        for t in range(n_steps):
            prenet_out = self.prenet(prev_frame)
            h_attn, c_attn = self.attn_rnn(torch.cat([prenet_out, ctx], dim=-1), (h_attn, c_attn))
            loc_feat = self.loc_proj(self.loc_conv(torch.stack([attn_w, attn_cum], dim=1)).transpose(1, 2))
            energy = self.v_proj(torch.tanh(self.q_proj(h_attn).unsqueeze(1) + processed_k + loc_feat)).squeeze(-1)
            energy = energy.masked_fill(text_mask, -1e4)
            attn_w = F.softmax(energy, dim=-1)
            ctx = torch.bmm(attn_w.unsqueeze(1), enc_out).squeeze(1)
            attn_cum = attn_cum + attn_w

            h_dec, c_dec = self.dec_rnn(torch.cat([h_attn, ctx], dim=-1), (h_dec, c_dec))
            dec_ctx = torch.cat([h_dec, ctx], dim=-1)
            mel_outs.append(self.mel_proj(dec_ctx).view(B, self.n_mels, self.r))
            stop_outs.append(self.stop_proj(dec_ctx))
            attn_hist.append(attn_w)
            prev_frame = target_mel[:, :, (t + 1) * self.r - 1]

        mel_before = torch.cat(mel_outs, dim=-1)
        mel_after = mel_before + self.postnet(mel_before)
        return mel_before, mel_after, torch.cat(stop_outs, dim=-1), torch.stack(attn_hist, dim=1)


def guided_attention_loss(alignments, text_lens, step_lens, g=0.2):
    B = alignments.size(0)
    loss = alignments.new_tensor(0.0)
    for b in range(B):
        n_s = int(step_lens[b].item())
        n_t = int(text_lens[b].item())
        if n_s <= 0 or n_t <= 0:
            continue
        grid_s = torch.arange(n_s, device=alignments.device).float().unsqueeze(1) / n_s
        grid_t = torch.arange(n_t, device=alignments.device).float().unsqueeze(0) / n_t
        w = 1.0 - torch.exp(-((grid_s - grid_t) ** 2) / (2 * g * g))
        loss = loss + (alignments[b, :n_s, :n_t] * w).mean()
    return loss / B


class LJSpeechFullDataset(Dataset):
    def __init__(self, vocab_map, max_items=13500):
        self.items = []
        self.vocab_map = vocab_map
        meta_files = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)
        if not meta_files:
            return
        meta_path = meta_files[0]
        wav_dir = os.path.join(os.path.dirname(meta_path), "wavs")
        with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.reader(f, delimiter="|"):
                if len(row) < 2:
                    continue
                # Use normalized transcript (row[2]) when available
                text = (row[2] if len(row) >= 3 and row[2].strip() else row[1]).strip()
                if not (10 <= len(text) <= 150):
                    continue
                wav_path = os.path.join(wav_dir, f"{row[0]}.wav")
                if os.path.exists(wav_path):
                    self.items.append((wav_path, text))
                    if len(self.items) >= max_items:
                        return

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, text = self.items[idx]
        wav, _ = sf.read(path, dtype="float32")
        wav = trim_silence_np(wav)
        if np.max(np.abs(wav)) > 1e-4:
            wav = wav / np.max(np.abs(wav)) * 0.9
        wav = wav[: 22050 * 6]
        return torch.tensor(encode_text(text, self.vocab_map), dtype=torch.long), torch.from_numpy(wav)


def collate_fn(batch):
    texts, wavs = zip(*batch)
    t_lens = torch.tensor([len(t) for t in texts], dtype=torch.long)
    w_lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    max_t = int(t_lens.max().item())
    max_w = ((int(w_lens.max().item()) + 511) // 512) * 512
    t_pad = torch.zeros(len(texts), max_t, dtype=torch.long)
    w_pad = torch.zeros(len(wavs), max_w)
    for i, (t, w) in enumerate(zip(texts, wavs)):
        t_pad[i, : len(t)] = t
        w_pad[i, : len(w)] = w
    return t_pad, t_lens, w_pad, w_lens


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    vocab_map = build_vocab_map()
    mel_ext = MelExtractor().to(device)
    ds = LJSpeechFullDataset(vocab_map)
    print(f"Loaded {len(ds)} normalized LJSpeech utterances.")
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate_fn, num_workers=2)

    means, stds = [], []
    for i, (_, _, wavs, _) in enumerate(loader):
        with torch.no_grad():
            m = mel_ext(wavs.to(device))
            means.append(m.mean().item())
            stds.append(m.std().item())
        if i >= 20:
            break
    mel_mean = float(np.mean(means))
    mel_std = float(np.mean(stds))
    print(f"Dataset Mel stats: mean={mel_mean:.3f}, std={mel_std:.3f}")

    model = AttentionTTSModel(vocab_size=len(vocab_map)).to(device)
    model.mel_mean.fill_(mel_mean)
    model.mel_std.fill_(mel_std)

    epochs = 45
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tot_mel, tot_attn = 0.0, 0.0
        for texts, t_lens, wavs, w_lens in loader:
            texts, t_lens, wavs, w_lens = texts.to(device), t_lens.to(device), wavs.to(device), w_lens.to(device)
            with torch.no_grad():
                raw_mel = mel_ext(wavs)
                norm_mel = (raw_mel - mel_mean) / (mel_std + 1e-6)
                mel_lens = torch.clamp(w_lens // 256 + 1, max=norm_mel.size(-1))
                step_lens = mel_lens // model.r
                usable_frames = (norm_mel.size(-1) // model.r) * model.r
                norm_mel = norm_mel[:, :, :usable_frames]

            mel_before, mel_after, stop_logits, alignments = model(texts, norm_mel)
            n_steps = stop_logits.size(1)

            frame_idx = torch.arange(usable_frames, device=device).unsqueeze(0)
            frame_mask = (frame_idx < mel_lens.unsqueeze(1)).unsqueeze(1).float()
            mel_loss = (
                (F.l1_loss(mel_before, norm_mel, reduction="none") * frame_mask).sum()
                + (F.l1_loss(mel_after, norm_mel, reduction="none") * frame_mask).sum()
            ) / (frame_mask.sum() * 80.0 + 1e-6)

            step_idx = torch.arange(n_steps, device=device).unsqueeze(0)
            stop_target = (step_idx >= (step_lens - 1).unsqueeze(1)).float()
            stop_mask = (step_idx <= step_lens.unsqueeze(1)).float()
            # Upweight positive stop frames to ensure crisp stop_prob > 0.5
            pos_w = torch.where(stop_target > 0.5, 4.0, 1.0)
            stop_loss = (F.binary_cross_entropy_with_logits(stop_logits, stop_target, reduction="none") * stop_mask * pos_w).sum() / (stop_mask.sum() + 1e-6)

            attn_loss = guided_attention_loss(alignments, t_lens, step_lens)
            loss = mel_loss + stop_loss + 5.0 * attn_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_mel += mel_loss.item()
            tot_attn += attn_loss.item()

        scheduler.step()
        print(f"Epoch {epoch:02d}/{epochs} ({time.time()-t0:.1f}s) | Mel L1: {tot_mel/len(loader):.4f} | GuidedAttn: {tot_attn/len(loader):.4f}")

    torch.save({"model_state_dict": model.state_dict()}, "/kaggle/working/tts_acoustic_v4.pt")
    print("Saved /kaggle/working/tts_acoustic_v4.pt")


if __name__ == "__main__":
    main()

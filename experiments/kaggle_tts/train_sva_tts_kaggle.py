"""Kaggle GPU Training Script for full SVA-TTS (TextEncoder + AcousticModel + NeuralVocoder on LJSpeech)."""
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

DEFAULT_VOCAB = list(" abcdefghijklmnopqrstuvwxyz.,!?'-\"")


def build_vocab_map(vocab=DEFAULT_VOCAB):
    v = {"<pad>": 0, "<unk>": 1}
    for ch in vocab:
        if ch not in v:
            v[ch] = len(v)
    return v


def encode_text(text: str, vocab_map: dict, max_len: int = 160):
    return [vocab_map.get(ch, 1) for ch in text.lower().strip()[:max_len]]


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=4, n_heads=4, max_len=512, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = SinusoidalPE(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, token_ids):
        mask = token_ids.eq(0)
        x = self.pos(self.emb(token_ids))
        return self.encoder(x, src_key_padding_mask=mask)


class DurationPredictor(nn.Module):
    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.proj(h).squeeze(-1)


class AcousticModel(nn.Module):
    def __init__(self, d_model=256, n_mels=80, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.duration_predictor = DurationPredictor(d_model, dropout)
        self.pos = SinusoidalPE(d_model, max_len=2048)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout, batch_first=True)
        self.decoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.mel_proj = nn.Linear(d_model, n_mels)

    def forward(self, enc, max_mel_len=None):
        log_dur = self.duration_predictor(enc)
        if max_mel_len is None:
            dur = torch.clamp(torch.round(torch.exp(log_dur) - 1.0), min=1.0, max=20.0)
            max_mel_len = max(16, int(dur.sum(dim=1).max().item()))
        x = F.interpolate(enc.transpose(1, 2), size=max_mel_len, mode="linear", align_corners=False).transpose(1, 2)
        x = self.decoder(self.pos(x))
        return self.mel_proj(x).transpose(1, 2), log_dur


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs = nn.ModuleList()
        for d in dilations:
            pad = (kernel_size * d - d) // 2
            self.convs.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=pad),
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=(kernel_size - 1) // 2),
                )
            )

    def forward(self, x):
        for c in self.convs:
            x = x + c(x)
        return x


class NeuralVocoder(nn.Module):
    def __init__(self, n_mels=80, upsample_rates=(8, 8, 2, 2), upsample_initial_channel=256):
        super().__init__()
        self.conv_pre = nn.Conv1d(n_mels, upsample_initial_channel, 7, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for rate in upsample_rates:
            next_ch = max(ch // 2, 16)
            self.ups.append(nn.ConvTranspose1d(ch, next_ch, kernel_size=rate * 2, stride=rate, padding=rate // 2))
            self.resblocks.append(nn.ModuleList([ResBlock1D(next_ch, 3), ResBlock1D(next_ch, 7)]))
            ch = next_ch
        self.conv_post = nn.Conv1d(ch, 1, 7, padding=3)

    def forward(self, mel):
        x = self.conv_pre(mel)
        for up, blocks in zip(self.ups, self.resblocks):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            x = sum(b(x) for b in blocks) / len(blocks)
        x = F.leaky_relu(x, 0.1)
        return torch.tanh(self.conv_post(x)).squeeze(1)


class SVATTSModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_map = build_vocab_map()
        self.text_encoder = TextEncoder(len(self.vocab_map))
        self.acoustic_model = AcousticModel()
        self.vocoder = NeuralVocoder()

    def forward(self, token_ids, max_mel_len=None):
        enc = self.text_encoder(token_ids)
        return self.acoustic_model(enc, max_mel_len=max_mel_len)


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


def stft_loss(pred_wav, target_wav):
    loss = 0.0
    for n_fft in (256, 512, 1024):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=pred_wav.device)
        p_mag = torch.stft(pred_wav, n_fft, hop, window=win, return_complex=True).abs()
        t_mag = torch.stft(target_wav, n_fft, hop, window=win, return_complex=True).abs()
        loss = loss + F.l1_loss(torch.log(p_mag + 1e-5), torch.log(t_mag + 1e-5))
    return loss / 3.0


class LJSpeechDataset(Dataset):
    def __init__(self, vocab_map, max_items=4000):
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
        wav = wav[: 22050 * 4]
        return torch.tensor(encode_text(text, self.vocab_map), dtype=torch.long), torch.from_numpy(wav)


def collate_fn(batch):
    texts, wavs = zip(*batch)
    max_t = max(len(t) for t in texts)
    max_w = ((max(len(w) for w in wavs) + 255) // 256) * 256
    t_pad = torch.zeros(len(texts), max_t, dtype=torch.long)
    w_pad = torch.zeros(len(wavs), max_w)
    for i, (t, w) in enumerate(zip(texts, wavs)):
        t_pad[i, : len(t)] = t
        w_pad[i, : len(w)] = w
    return t_pad, w_pad


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = SVATTSModel().to(device)
    mel_ext = MelExtractor().to(device)
    ds = LJSpeechDataset(model.vocab_map, max_items=4000)
    print(f"Loaded {len(ds)} LJSpeech clips. Params: {sum(p.numel() for p in model.parameters()):,}")
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=2)

    opt_acoustic = torch.optim.AdamW(list(model.text_encoder.parameters()) + list(model.acoustic_model.parameters()), lr=3e-4)
    opt_vocoder = torch.optim.AdamW(model.vocoder.parameters(), lr=2e-4)

    for epoch in range(1, 13):
        model.train()
        t0 = time.time()
        mel_tot, voc_tot = 0.0, 0.0
        for texts, wavs in loader:
            texts, wavs = texts.to(device), wavs.to(device)
            with torch.no_grad():
                target_mel = mel_ext(wavs)

            # 1. Train AcousticModel
            pred_mel, _ = model(texts, max_mel_len=target_mel.size(-1))
            mel_loss = F.l1_loss(pred_mel, target_mel)
            opt_acoustic.zero_grad(set_to_none=True)
            mel_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_acoustic.step()
            mel_tot += mel_loss.item()

            # 2. Train NeuralVocoder on random 32-frame crop (~8192 samples) for speed
            t_frames = target_mel.size(-1)
            if t_frames > 32:
                start = torch.randint(0, t_frames - 32, (1,)).item()
                mel_crop = target_mel[:, :, start : start + 32]
                wav_crop = wavs[:, start * 256 : (start + 32) * 256]
                pred_wav = model.vocoder(mel_crop)
                min_len = min(pred_wav.size(-1), wav_crop.size(-1))
                voc_loss = stft_loss(pred_wav[:, :min_len], wav_crop[:, :min_len]) + F.l1_loss(pred_wav[:, :min_len], wav_crop[:, :min_len])
                opt_vocoder.zero_grad(set_to_none=True)
                voc_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.vocoder.parameters(), 1.0)
                opt_vocoder.step()
                voc_tot += voc_loss.item()

        print(f"Epoch {epoch:02d} ({time.time()-t0:.1f}s) | Mel L1: {mel_tot/len(loader):.4f} | Vocoder Loss: {voc_tot/len(loader):.4f}")

    torch.save({"model_state_dict": model.state_dict()}, "/kaggle/working/tts.pt")
    print("Saved /kaggle/working/tts.pt")


if __name__ == "__main__":
    main()

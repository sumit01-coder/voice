"""Kaggle GPU Training Script: SVA-TTS Acoustic v5 (Phoneme G2P + <eos> + Scheduled Sampling)."""
import csv
import glob
import math
import os
import re
import time
import unicodedata

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Exact PHONEME_VOCAB matching d:\voice\nlp\phonemizer.py
PHONEME_VOCAB = [
    "<pad>", "<unk>", "<eos>", " ",
    ".", ",", "!", "?", "-",
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY",
    "P", "R", "S", "SH", "T", "TH",
    "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
VOCAB_MAP = {tok: i for i, tok in enumerate(PHONEME_VOCAB)}

_LEXICON = {
    "a": ["AH"], "an": ["AE", "N"], "the": ["DH", "AH"], "i": ["AY"],
    "you": ["Y", "UW"], "your": ["Y", "AO", "R"], "he": ["HH", "IY"], "she": ["SH", "IY"],
    "we": ["W", "IY"], "they": ["DH", "EY"], "it": ["IH", "T"], "is": ["IH", "Z"],
    "are": ["AA", "R"], "was": ["W", "AA", "Z"], "were": ["W", "ER"], "be": ["B", "IY"],
    "have": ["HH", "AE", "V"], "has": ["HH", "AE", "Z"], "do": ["D", "UW"], "does": ["D", "AH", "Z"],
    "hello": ["HH", "AH", "L", "OW"], "hi": ["HH", "AY"], "how": ["HH", "AW"],
    "what": ["W", "AH", "T"], "who": ["HH", "UW"], "where": ["W", "EH", "R"], "when": ["W", "EH", "N"],
    "why": ["W", "AY"], "today": ["T", "AH", "D", "EY"], "one": ["W", "AH", "N"], "two": ["T", "UW"],
    "there": ["DH", "EH", "R"], "their": ["DH", "EH", "R"], "this": ["DH", "IH", "S"],
    "that": ["DH", "AE", "T"], "of": ["AH", "V"], "to": ["T", "UW"], "and": ["AE", "N", "D"],
    "for": ["F", "AO", "R"], "with": ["W", "IH", "DH"], "from": ["F", "R", "AH", "M"],
    "through": ["TH", "R", "UW"], "though": ["DH", "OW"], "know": ["N", "OW"], "people": ["P", "IY", "P", "AH", "L"],
}
_VOWELS = set("aeiouy")
_DIGRAPHS = (
    ("tion", ["SH", "AH", "N"]), ("sion", ["ZH", "AH", "N"]), ("igh", ["AY"]),
    ("ough", ["AO"]), ("eigh", ["EY"]), ("tch", ["CH"]), ("dge", ["JH"]),
    ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]), ("ph", ["F"]),
    ("wh", ["W"]), ("ng", ["NG"]), ("qu", ["K", "W"]), ("ck", ["K"]),
    ("ee", ["IY"]), ("ea", ["IY"]), ("oo", ["UW"]), ("ou", ["AW"]),
    ("ow", ["OW"]), ("ai", ["EY"]), ("ay", ["EY"]), ("oi", ["OY"]),
    ("oy", ["OY"]), ("au", ["AO"]), ("aw", ["AO"]), ("ar", ["AA", "R"]),
    ("er", ["ER"]), ("ir", ["ER"]), ("ur", ["ER"]), ("or", ["AO", "R"]),
)
_CONS = {"b": ["B"], "d": ["D"], "f": ["F"], "h": ["HH"], "j": ["JH"], "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "p": ["P"], "r": ["R"], "s": ["S"], "t": ["T"], "v": ["V"], "w": ["W"], "x": ["K", "S"], "z": ["Z"]}
_SV = {"a": ["AE"], "e": ["EH"], "i": ["IH"], "o": ["AA"], "u": ["AH"], "y": ["IY"]}
_LV = {"a": ["EY"], "e": ["IY"], "i": ["AY"], "o": ["OW"], "u": ["UW"], "y": ["AY"]}


def word_to_phonemes(word: str):
    w = word.lower().strip("'")
    if not w:
        return []
    if w in _LEXICON:
        return list(_LEXICON[w])
    phones, i, n = [], 0, len(w)
    silent_e = n >= 3 and w.endswith("e") and w[-2] not in _VOWELS and any(c in _VOWELS for c in w[:-1])
    while i < n:
        ch = w[i]
        if silent_e and i == n - 1:
            break
        if i == 0 and n >= 3 and w[:2] in ("kn", "gn", "wr"):
            i += 1
            continue
        if i + 1 < n and w[i + 1] == ch and ch not in _VOWELS:
            i += 1
            continue
        matched = False
        for pat, out in _DIGRAPHS:
            if w.startswith(pat, i):
                phones.extend(out)
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        nxt = w[i + 1] if i + 1 < n else ""
        if ch == "c":
            phones.append("S" if nxt in ("e", "i", "y") else "K")
        elif ch == "g":
            phones.append("JH" if nxt in ("e", "i", "y") else "G")
        elif ch == "y":
            phones.append("Y" if i == 0 else ("AY" if n <= 3 else "IY"))
        elif ch in _SV:
            phones.extend(_LV[ch] if (silent_e and i == n - 3) or (i == n - 1 and ch in ("e", "o")) else _SV[ch])
        elif ch in _CONS:
            phones.extend(_CONS[ch])
        i += 1
    return phones or ["AH"]


def encode_phonemes(text: str):
    clean = unicodedata.normalize("NFC", text).lower()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[.,!?\-]", clean)
    seq = []
    for tok in tokens:
        if tok in (".", ",", "!", "?", "-"):
            seq.append(tok)
        else:
            if seq and seq[-1] not in (" ", "-"):
                seq.append(" ")
            seq.extend(word_to_phonemes(tok))
    seq.append("<eos>")
    return [VOCAB_MAP.get(p, 1) for p in seq]


def trim_silence_np(wav: np.ndarray, threshold: float = 0.015) -> np.ndarray:
    idx = np.where(np.abs(wav) > threshold)[0]
    if len(idx) == 0:
        return wav
    return wav[max(0, int(idx[0]) - 2205) : min(len(wav), int(idx[-1]) + 2205)]


class MelExtractor(nn.Module):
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


class AttentionTTSModel(nn.Module):
    def __init__(self, vocab_size=len(PHONEME_VOCAB), n_mels=80, enc_dim=256, dec_dim=512, prenet_dim=128, attn_dim=128, reduction_factor=2):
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

    def forward(self, token_ids, target_mel, teacher_forcing_ratio=1.0):
        B, _, T_mel = target_mel.shape
        T_text = token_ids.size(1)
        x = self.enc_convs(self.emb(token_ids).transpose(1, 2)).transpose(1, 2)
        enc_out, _ = self.enc_lstm(x)
        processed_k = self.k_proj(enc_out)
        text_mask = token_ids.eq(0)

        n_steps = T_mel // self.r
        h_attn = enc_out.new_zeros(B, self.dec_dim); c_attn = enc_out.new_zeros(B, self.dec_dim)
        h_dec = enc_out.new_zeros(B, self.dec_dim); c_dec = enc_out.new_zeros(B, self.dec_dim)
        attn_w = enc_out.new_zeros(B, T_text); attn_cum = enc_out.new_zeros(B, T_text)
        ctx = enc_out.new_zeros(B, self.enc_dim); prev_frame = enc_out.new_zeros(B, self.n_mels)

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
            mel_step = self.mel_proj(dec_ctx).view(B, self.n_mels, self.r)
            mel_outs.append(mel_step)
            stop_outs.append(self.stop_proj(dec_ctx))
            attn_hist.append(attn_w)

            gt_next = target_mel[:, :, (t + 1) * self.r - 1]
            if teacher_forcing_ratio >= 1.0:
                prev_frame = gt_next
            else:
                use_gt = (torch.rand(B, 1, device=enc_out.device) < teacher_forcing_ratio).float()
                prev_frame = use_gt * gt_next + (1.0 - use_gt) * mel_step[:, :, -1]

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


class LJSpeechPhonemeDataset(Dataset):
    def __init__(self, max_items=13500):
        self.items = []
        meta_files = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)
        if not meta_files:
            return
        meta_path = meta_files[0]
        wav_dir = os.path.join(os.path.dirname(meta_path), "wavs")
        with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.reader(f, delimiter="|"):
                if len(row) < 2:
                    continue
                text = (row[2] if len(row) >= 3 and row[2].strip() else row[1]).strip()
                if not (8 <= len(text) <= 150):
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
        return torch.tensor(encode_phonemes(text), dtype=torch.long), torch.from_numpy(wav)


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
    mel_ext = MelExtractor().to(device)
    ds = LJSpeechPhonemeDataset()
    print(f"Loaded {len(ds)} phoneme-encoded LJSpeech utterances.")
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate_fn, num_workers=2)

    # Compute unpadded Mel stats only
    all_vals = []
    for i, (_, _, wavs, w_lens) in enumerate(loader):
        with torch.no_grad():
            m = mel_ext(wavs.to(device))
            mel_lens = torch.clamp(w_lens.to(device) // 256, max=m.size(-1))
            for b in range(m.size(0)):
                all_vals.append(m[b, :, : mel_lens[b]].reshape(-1).cpu())
        if i >= 25:
            break
    cat_vals = torch.cat(all_vals)
    mel_mean = float(cat_vals.mean().item())
    mel_std = float(cat_vals.std().item())
    print(f"Unpadded Dataset Mel stats: mean={mel_mean:.3f}, std={mel_std:.3f}")

    model = AttentionTTSModel(vocab_size=len(PHONEME_VOCAB)).to(device)
    model.mel_mean.fill_(mel_mean)
    model.mel_std.fill_(mel_std)

    epochs = 50
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tf_ratio = 1.0 if epoch <= 8 else max(0.6, 1.0 - 0.02 * (epoch - 8))
        tot_mel, tot_attn = 0.0, 0.0
        for texts, t_lens, wavs, w_lens in loader:
            texts, t_lens, wavs, w_lens = texts.to(device), t_lens.to(device), wavs.to(device), w_lens.to(device)
            with torch.no_grad():
                raw_mel = mel_ext(wavs)
                norm_mel = (raw_mel - mel_mean) / (mel_std + 1e-6)
                mel_lens = torch.clamp(w_lens // 256, max=norm_mel.size(-1))
                step_lens = torch.clamp(mel_lens // model.r, min=1)
                usable_frames = (norm_mel.size(-1) // model.r) * model.r
                norm_mel = norm_mel[:, :, :usable_frames]

            mel_before, mel_after, stop_logits, alignments = model(texts, norm_mel, teacher_forcing_ratio=tf_ratio)
            n_steps = stop_logits.size(1)

            frame_idx = torch.arange(usable_frames, device=device).unsqueeze(0)
            frame_mask = (frame_idx < mel_lens.unsqueeze(1)).unsqueeze(1).float()
            mel_loss = (
                (F.l1_loss(mel_before, norm_mel, reduction="none") * frame_mask).sum()
                + (F.l1_loss(mel_after, norm_mel, reduction="none") * frame_mask).sum()
                + 0.2 * (F.mse_loss(mel_after, norm_mel, reduction="none") * frame_mask).sum()
            ) / (frame_mask.sum() * 80.0 + 1e-6)

            step_idx = torch.arange(n_steps, device=device).unsqueeze(0)
            stop_target = (step_idx >= (step_lens - 2).unsqueeze(1)).float()
            stop_mask = (step_idx <= (step_lens + 2).unsqueeze(1)).float()
            pos_w = torch.where(stop_target > 0.5, 15.0, 1.0)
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
        print(f"Epoch {epoch:02d}/{epochs} ({time.time()-t0:.1f}s) | TF={tf_ratio:.2f} | Mel L1: {tot_mel/len(loader):.4f} | GuidedAttn: {tot_attn/len(loader):.4f}")

    torch.save({"model_state_dict": model.state_dict(), "use_phonemes": True}, "/kaggle/working/tts_acoustic_v5.pt")
    print("Saved /kaggle/working/tts_acoustic_v5.pt")


if __name__ == "__main__":
    main()

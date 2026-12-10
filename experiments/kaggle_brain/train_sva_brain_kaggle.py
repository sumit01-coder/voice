"""Kaggle GPU Training Script for SVA-Tokenizer + SVA-Brain (TinyStories English LLM)."""
import csv
import glob
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# 1. SVA-Tokenizer (English BPE)
# ---------------------------------------------------------------------------
class BPETokenizer:
    SPECIAL_TOKENS = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}

    def __init__(self):
        self.vocab = dict(self.SPECIAL_TOKENS)
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.merges = []

    @staticmethod
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return re.sub(r"\s+", " ", text).strip()

    def train(self, texts, vocab_size: int = 4096):
        word_freqs = Counter()
        for t in texts:
            for w in self.normalize(t).split(" "):
                if w:
                    word_freqs[tuple(w) + ("</w>",)] += 1

        chars = sorted({ch for w in word_freqs for ch in w})
        for ch in chars:
            if ch not in self.vocab:
                idx = len(self.vocab)
                self.vocab[ch] = idx
                self.id_to_token[idx] = ch

        while len(self.vocab) < vocab_size:
            pairs = Counter()
            for word, freq in word_freqs.items():
                for i in range(len(word) - 1):
                    pairs[(word[i], word[i + 1])] += freq
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            self.merges.append(best)
            merged = "".join(best)
            if merged not in self.vocab:
                idx = len(self.vocab)
                self.vocab[merged] = idx
                self.id_to_token[idx] = merged

            new_freqs = {}
            for word, freq in word_freqs.items():
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_freqs[tuple(new_word)] = freq
            word_freqs = new_freqs

    def encode(self, text: str, add_special_tokens: bool = False):
        merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        ids = [self.vocab["<bos>"]] if add_special_tokens else []
        for w in self.normalize(text).split(" "):
            if not w:
                continue
            word = list(w) + ["</w>"]
            while len(word) > 1:
                pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
                best = min(pairs, key=lambda p: merge_ranks.get(p, float("inf")))
                if best not in merge_ranks:
                    break
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                        new_word.append("".join(best))
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                word = new_word
            for tok in word:
                ids.append(self.vocab.get(tok, self.vocab["<unk>"]))
        if add_special_tokens:
            ids.append(self.vocab["<eos>"])
        return ids

    def decode(self, ids):
        toks = [self.id_to_token.get(i, "<unk>") for i in ids if i not in (0, 2, 3)]
        return "".join(toks).replace("</w>", " ").strip()

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f)


# ---------------------------------------------------------------------------
# 2. SVA-Brain Transformer Decoder (~10M+ params)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SVABrainLM(nn.Module):
    def __init__(self, vocab_size=4096, n_layers=6, n_heads=8, d_model=512, d_ff=2048, max_seq_len=256, dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, max_seq_len, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


class TokenDataset(Dataset):
    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.tokens[start : start + self.seq_len]
        y = self.tokens[start + 1 : start + 1 + self.seq_len]
        return x, y


def load_tinystories_texts(max_stories: int = 20000):
    texts = []
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row.get("text") or row.get("story") or ""
                if text:
                    texts.append(text)
                    if len(texts) >= max_stories:
                        return texts
    return texts


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    texts = load_tinystories_texts(max_stories=20000)
    print(f"Loaded {len(texts)} stories.")

    tokenizer = BPETokenizer()
    tokenizer.train(texts[:5000], vocab_size=4096)
    tokenizer.save("/kaggle/working/vocabulary.json")
    print(f"Tokenizer trained. Vocab size: {len(tokenizer.vocab)}")

    all_ids = []
    for t in texts:
        all_ids.extend(tokenizer.encode(t, add_special_tokens=True))
    data = torch.tensor(all_ids, dtype=torch.long)
    split = int(0.95 * len(data))
    train_ds = TokenDataset(data[:split], seq_len=256)
    val_ds = TokenDataset(data[split:], seq_len=256)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, drop_last=True)

    model = SVABrainLM(vocab_size=len(tokenizer.vocab), max_seq_len=256).to(device)
    print(f"SVA-Brain parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    for epoch in range(1, 4):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            if (step + 1) % 200 == 0:
                print(f"Epoch {epoch} | Step {step+1}/{len(train_loader)} | Loss {total_loss/(step+1):.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss += loss.item()
        val_loss /= max(1, len(val_loader))
        print(f"Epoch {epoch} done in {time.time()-t0:.1f}s | Val Loss: {val_loss:.4f} | PPL: {math.exp(min(val_loss, 20)):.2f}")

    torch.save({"model_state_dict": model.state_dict()}, "/kaggle/working/brain.pt")
    print("Saved /kaggle/working/brain.pt and /kaggle/working/vocabulary.json")


if __name__ == "__main__":
    main()

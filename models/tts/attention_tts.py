"""Attention-aligned Tacotron-style English TTS model for SVA-TTS (v4 char + v5 phoneme)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tts.text_encoder import DEFAULT_VOCAB, build_vocab_map, encode_text
from models.tts.vocoder import clean_waveform, mel_to_waveform_griffin_lim
from nlp.phonemizer import PHONEME_VOCAB, build_phoneme_vocab_map, encode_phonemes
from nlp.text_normalizer import normalize_for_speech


class AttentionTTSModel(nn.Module):
    """Encoder-Decoder Attention TTS supporting both character (v4) and phoneme (v5) vocabs."""

    def __init__(
        self,
        vocab_size: Optional[int] = None,
        n_mels: int = 80,
        enc_dim: int = 256,
        dec_dim: int = 512,
        prenet_dim: int = 128,
        attn_dim: int = 128,
        sample_rate: int = 22050,
        hop_length: int = 256,
        reduction_factor: int = 2,
        use_phonemes: bool = False,
    ) -> None:
        super().__init__()
        self.use_phonemes = use_phonemes
        if use_phonemes:
            self.vocab_map = build_phoneme_vocab_map(PHONEME_VOCAB)
        else:
            self.vocab_map = build_vocab_map(DEFAULT_VOCAB)
        if vocab_size is None:
            vocab_size = len(self.vocab_map)

        self.n_mels = n_mels
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.r = reduction_factor

        # Mel normalization buffers (populated from dataset during training)
        self.register_buffer("mel_mean", torch.tensor(-5.5))
        self.register_buffer("mel_std", torch.tensor(2.5))
        self.neural_vocoder: Optional[nn.Module] = None

        # Encoder: Embedding -> 3x Conv1d -> BiLSTM
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.enc_convs = nn.Sequential(
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2),
            nn.BatchNorm1d(enc_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2),
            nn.BatchNorm1d(enc_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2),
            nn.BatchNorm1d(enc_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.enc_lstm = nn.LSTM(enc_dim, enc_dim // 2, batch_first=True, bidirectional=True)

        # Decoder PreNet
        self.prenet = nn.Sequential(
            nn.Linear(n_mels, prenet_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(prenet_dim, prenet_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

        # Location-Sensitive Attention
        self.q_proj = nn.Linear(dec_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(enc_dim, attn_dim, bias=False)
        self.loc_conv = nn.Conv1d(2, 32, kernel_size=31, padding=15, bias=False)
        self.loc_proj = nn.Linear(32, attn_dim, bias=False)
        self.v_proj = nn.Linear(attn_dim, 1, bias=False)

        # Decoder RNNs
        self.attn_rnn = nn.LSTMCell(prenet_dim + enc_dim, dec_dim)
        self.dec_rnn = nn.LSTMCell(dec_dim + enc_dim, dec_dim)

        # Outputs (predict r mel frames per decoder step)
        self.mel_proj = nn.Linear(dec_dim + enc_dim, n_mels * self.r)
        self.stop_proj = nn.Linear(dec_dim + enc_dim, 1)

        # PostNet residual refiner
        self.postnet = nn.Sequential(
            nn.Conv1d(n_mels, 256, 5, padding=2),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Conv1d(256, 256, 5, padding=2),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Conv1d(256, 256, 5, padding=2),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Conv1d(256, n_mels, 5, padding=2),
        )

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids).transpose(1, 2)
        x = self.enc_convs(x).transpose(1, 2)
        enc_out, _ = self.enc_lstm(x)
        return enc_out

    def _step_attention(
        self,
        h_attn: torch.Tensor,
        enc_out: torch.Tensor,
        processed_k: torch.Tensor,
        attn_weights_cat: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        loc_feat = self.loc_proj(self.loc_conv(attn_weights_cat).transpose(1, 2))
        energy = self.v_proj(torch.tanh(self.q_proj(h_attn).unsqueeze(1) + processed_k + loc_feat)).squeeze(-1)
        if text_mask is not None:
            energy = energy.masked_fill(text_mask, -1e4)
        attn_w = F.softmax(energy, dim=-1)
        ctx = torch.bmm(attn_w.unsqueeze(1), enc_out).squeeze(1)
        return ctx, attn_w

    def forward(
        self,
        token_ids: torch.Tensor,
        target_mel: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Teacher-forced (or scheduled-sampled) forward pass. target_mel: [B, n_mels, T_mel]."""
        B, _, T_mel = target_mel.shape
        T_text = token_ids.size(1)

        enc_out = self.encode(token_ids)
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
            attn_cat = torch.stack([attn_w, attn_cum], dim=1)
            ctx, attn_w = self._step_attention(h_attn, enc_out, processed_k, attn_cat, text_mask)
            attn_cum = attn_cum + attn_w

            h_dec, c_dec = self.dec_rnn(torch.cat([h_attn, ctx], dim=-1), (h_dec, c_dec))
            dec_ctx = torch.cat([h_dec, ctx], dim=-1)
            mel_step = self.mel_proj(dec_ctx).view(B, self.n_mels, self.r)
            stop_step = self.stop_proj(dec_ctx)

            mel_outs.append(mel_step)
            stop_outs.append(stop_step)
            attn_hist.append(attn_w)

            gt_next = target_mel[:, :, (t + 1) * self.r - 1]
            if teacher_forcing_ratio >= 1.0 or not self.training:
                prev_frame = gt_next
            else:
                use_gt = (torch.rand(B, 1, device=enc_out.device) < teacher_forcing_ratio).float()
                prev_frame = use_gt * gt_next + (1.0 - use_gt) * mel_step[:, :, -1]

        mel_before = torch.cat(mel_outs, dim=-1)
        mel_after = mel_before + self.postnet(mel_before)
        stop_logits = torch.cat(stop_outs, dim=-1)
        alignments = torch.stack(attn_hist, dim=1)
        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "stop_logits": stop_logits,
            "alignments": alignments,
        }

    @torch.no_grad()
    def synthesize(self, text: str, max_steps: int = 250) -> torch.Tensor:
        """Autoregressively synthesize English text into waveform [1, T_audio]."""
        was_training = self.training
        self.eval()
        # Tacotron-style PreNet dropout stays active during inference
        self.prenet.train()
        device = next(self.parameters()).device
        clean = normalize_for_speech(text or "") or "hello"
        if self.use_phonemes:
            token_ids = encode_phonemes(clean, self.vocab_map, add_eos=True).unsqueeze(0).to(device)
        else:
            token_ids = encode_text(clean, self.vocab_map).unsqueeze(0).to(device)
        B, T_text = token_ids.shape

        enc_out = self.encode(token_ids)
        processed_k = self.k_proj(enc_out)

        h_attn = enc_out.new_zeros(B, self.dec_dim)
        c_attn = enc_out.new_zeros(B, self.dec_dim)
        h_dec = enc_out.new_zeros(B, self.dec_dim)
        c_dec = enc_out.new_zeros(B, self.dec_dim)
        attn_w = enc_out.new_zeros(B, T_text)
        attn_cum = enc_out.new_zeros(B, T_text)
        ctx = enc_out.new_zeros(B, self.enc_dim)
        prev_frame = enc_out.new_zeros(B, self.n_mels)

        mel_outs = []
        min_steps = max(12, T_text * 2)
        step_limit = min(max_steps, max(40, T_text * 4))
        last_peak = -1
        stall_count = 0
        for step in range(step_limit):
            prenet_out = self.prenet(prev_frame)
            h_attn, c_attn = self.attn_rnn(torch.cat([prenet_out, ctx], dim=-1), (h_attn, c_attn))
            attn_cat = torch.stack([attn_w, attn_cum], dim=1)
            ctx, attn_w = self._step_attention(h_attn, enc_out, processed_k, attn_cat)
            attn_cum = attn_cum + attn_w

            h_dec, c_dec = self.dec_rnn(torch.cat([h_attn, ctx], dim=-1), (h_dec, c_dec))
            dec_ctx = torch.cat([h_dec, ctx], dim=-1)
            mel_step = self.mel_proj(dec_ctx).view(B, self.n_mels, self.r)
            stop_prob = torch.sigmoid(self.stop_proj(dec_ctx)).item()

            mel_outs.append(mel_step)
            prev_frame = mel_step[:, :, -1]

            peak = int(attn_w.argmax(dim=-1).item())
            if peak == last_peak:
                stall_count += 1
            else:
                stall_count = 0
                last_peak = peak

            if step >= min_steps and (stop_prob > 0.30 or (peak >= max(0, T_text - 5) and stall_count >= 6)):
                break

        mel_std = torch.cat(mel_outs, dim=-1)
        mel_std = mel_std + self.postnet(mel_std)
        log_mel = mel_std * self.mel_std + self.mel_mean
        if self.neural_vocoder is not None:
            waveform = self.neural_vocoder(log_mel)
            waveform = clean_waveform(waveform, sample_rate=self.sample_rate, target_peak=0.85)
        else:
            waveform = mel_to_waveform_griffin_lim(
                log_mel, sample_rate=self.sample_rate, hop_length=self.hop_length, n_iter=60
            )
        if was_training:
            self.train()
        return waveform

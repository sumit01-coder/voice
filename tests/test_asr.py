"""Comprehensive pytest suite for Phase 5 SVA-ASR."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

# Ensure workspace root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.preprocessing import frame_audio, normalize_audio, trim_silence
from audio.spectrogram import MelSpectrogramExtractor
from evaluation.asr_metrics import compute_cer, compute_wer
from models.asr.decoder import CTCDecoder
from models.asr.train import SVAASRModel, load_checkpoint, save_checkpoint, train_step


def test_asr_config_valid():
    cfg_path = ROOT / "configs" / "asr_config.yaml"
    assert cfg_path.exists()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["audio"]["sample_rate"] == 16000
    assert cfg["audio"]["n_mels"] == 80
    assert cfg["audio"]["n_fft"] == 400
    assert cfg["audio"]["hop_length"] == 160
    assert cfg["model"]["d_model"] == 256
    assert cfg["model"]["n_layers"] == 4
    assert cfg["model"]["n_heads"] == 4
    assert cfg["training"]["learning_rate"] == 3e-4
    assert cfg["vocab"]["tokens"][0] == "<blank>"


def test_audio_preprocessing():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    normed = normalize_audio(sine, target_peak=0.95)
    assert np.isclose(np.max(np.abs(normed)), 0.95, atol=1e-4)

    # Leading and trailing silence
    padded = np.concatenate([np.zeros(4000, dtype=np.float32), normed, np.zeros(4000, dtype=np.float32)])
    trimmed = trim_silence(padded, top_db=30.0)
    assert len(trimmed) < len(padded)
    assert len(trimmed) >= len(normed) - 800

    frames = frame_audio(normed, frame_length=400, hop_length=160)
    assert frames.ndim == 2
    assert frames.shape[1] == 400


def test_mel_spectrogram_extractor_shapes():
    extractor = MelSpectrogramExtractor(sample_rate=16000, n_mels=80, n_fft=400, hop_length=160)
    # 1D input: 1 second at 16kHz -> 101 frames with center=True
    wav_1d = torch.randn(16000)
    mel_1d = extractor(wav_1d)
    assert mel_1d.shape == (80, 101)
    assert torch.isfinite(mel_1d).all()

    # Batched 2D input
    wav_2d = torch.randn(3, 16000)
    mel_2d = extractor(wav_2d)
    assert mel_2d.shape == (3, 80, 101)
    assert torch.isfinite(mel_2d).all()


def test_ctc_decoder_greedy():
    decoder = CTCDecoder(d_model=16, vocab_size=5, blank_id=0)
    vocab = ["<blank>", "a", "b", "c", "d"]
    # Construct log_probs with deterministic argmax sequence: [0, 1, 1, 0, 2, 2, 2, 0, 1] -> "aba"
    seq = [0, 1, 1, 0, 2, 2, 2, 0, 1]
    log_probs = torch.full((1, len(seq), 5), -10.0)
    for t, idx in enumerate(seq):
        log_probs[0, t, idx] = 0.0

    ids = decoder.greedy_decode(log_probs)
    assert ids == [[1, 2, 1]]

    texts = decoder.greedy_decode(log_probs, vocab=vocab)
    assert texts == ["aba"]


def test_sva_asr_forward_and_smoke_training(tmp_path):
    torch.manual_seed(42)
    vocab = ["<blank>", " ", "a", "b", "c", "d", "e", "h", "l", "o"]
    model = SVAASRModel(
        sample_rate=16000,
        n_mels=80,
        n_fft=400,
        hop_length=160,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        vocab_size=len(vocab),
        blank_id=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # Synthetic audio-transcript pairs (2 samples, 1.0s each)
    waveforms = torch.randn(2, 16000)
    waveform_lengths = torch.tensor([16000, 16000], dtype=torch.long)
    # Targets: "hello" -> [7, 6, 8, 8, 9], "abc" -> [2, 3, 4]
    targets = torch.tensor([7, 6, 8, 8, 9, 2, 3, 4], dtype=torch.long)
    target_lengths = torch.tensor([5, 3], dtype=torch.long)

    # Forward pass check
    log_probs, out_lengths = model(waveforms, waveform_lengths)
    assert log_probs.ndim == 3
    assert log_probs.shape[0] == 2
    assert log_probs.shape[2] == len(vocab)
    assert out_lengths is not None

    # Smoke CTC training loop: verify loss decreases
    losses = []
    for _ in range(15):
        loss = train_step(
            model=model,
            optimizer=optimizer,
            waveforms=waveforms,
            targets=targets,
            target_lengths=target_lengths,
            waveform_lengths=waveform_lengths,
        )
        losses.append(loss)

    assert losses[-1] < losses[0], f"Expected CTC loss to decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Checkpoint save & load
    ckpt_path = tmp_path / "asr_ckpt.pt"
    save_checkpoint(ckpt_path, model, optimizer, epoch=1)
    assert ckpt_path.exists()
    loaded = load_checkpoint(ckpt_path, model, optimizer)
    assert loaded["epoch"] == 1


def test_wer_and_cer():
    assert compute_wer("hello world", "hello world") == 0.0
    assert compute_cer("hello", "hello") == 0.0

    # 1 substitution out of 2 words -> WER = 0.5
    assert compute_wer("hello world", "hello earth") == pytest.approx(0.5)
    # 1 substitution out of 5 chars -> CER = 0.2
    assert compute_cer("hello", "hallo") == pytest.approx(0.2)

    # Empty reference edge cases
    assert compute_wer("", "") == 0.0
    assert compute_wer("", "hello") == 1.0
    assert compute_cer("", "") == 0.0
    assert compute_cer("", "a") == 1.0

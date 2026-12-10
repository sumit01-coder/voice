from pathlib import Path

import pytest
import torch

from evaluation.tts_metrics import compute_mel_l1, compute_rtf
from models.tts import (
    AcousticModel,
    NeuralVocoder,
    NeuralVocoderV5,
    SVATTSModel,
    TextEncoder,
    build_vocab_map,
    clean_waveform,
    encode_text,
    load_checkpoint,
    load_tts_config,
    save_checkpoint,
    train_step,
)
from models.tts.attention_tts import AttentionTTSModel


def test_text_encoder_shape():
    encoder = TextEncoder(vocab_size=35, d_model=64, n_layers=2, n_heads=4)
    token_ids = torch.randint(0, 35, (2, 12))
    out = encoder(token_ids)
    assert out.shape == (2, 12, 64)


def test_acoustic_model_shape():
    acoustic = AcousticModel(d_model=64, n_mels=80, n_layers=2, n_heads=4)
    enc_out = torch.randn(2, 10, 64)
    durations = torch.full((2, 10), 3.0)
    mel, log_dur = acoustic(enc_out, target_durations=durations, max_mel_len=30)
    assert mel.shape == (2, 80, 30)
    assert log_dur.shape == (2, 10)


def test_neural_vocoder_shape():
    vocoder = NeuralVocoder(n_mels=80, upsample_rates=(8, 8, 2, 2), upsample_initial_channel=64)
    mel = torch.randn(2, 80, 16)
    wav = vocoder(mel)
    assert wav.shape == (2, 16 * 256)
    assert wav.min() >= -1.0 and wav.max() <= 1.0


def test_sva_tts_synthesize_end_to_end():
    cfg = load_tts_config("d:/voice/configs/tts_config.yaml")
    model = SVATTSModel(cfg)
    wav = model.synthesize("Hello world!")
    assert wav.ndim == 2
    assert wav.shape[0] == 1
    assert wav.shape[1] > 0
    assert wav.shape[1] % cfg["hop_length"] == 0


def test_smoke_training_loop_decreases_mel_loss():
    torch.manual_seed(42)
    cfg = {
        "sample_rate": 22050,
        "n_mels": 80,
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "hop_length": 256,
        "upsample_initial_channel": 64,
    }
    model = SVATTSModel(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    vocab_map = build_vocab_map()
    token_ids = encode_text("hello", vocab_map).unsqueeze(0)  # [1, 5]
    durations = torch.full((1, 5), 4.0)  # total mel len = 20
    target_mel = torch.randn(1, 80, 20)

    losses = []
    for _ in range(15):
        metrics = train_step(model, optimizer, token_ids, target_mel, target_durations=durations)
        losses.append(metrics["mel_l1"])

    assert losses[-1] < losses[0], f"Expected mel_l1 to decrease, got {losses[0]} -> {losses[-1]}"


def test_checkpoint_save_and_load(tmp_path: Path):
    cfg = {"d_model": 64, "n_layers": 2, "n_heads": 4, "upsample_initial_channel": 64}
    model = SVATTSModel(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    ckpt_path = tmp_path / "tts_ckpt.pt"

    save_checkpoint(model, optimizer, ckpt_path, step=7)
    model2 = SVATTSModel(cfg)
    step = load_checkpoint(ckpt_path, model2)
    assert step == 7


def test_tts_metrics():
    rtf = compute_rtf(0.25, 1.0)
    assert pytest.approx(rtf, rel=1e-6) == 0.25

    with pytest.raises(ValueError):
        compute_rtf(0.1, 0.0)

    a = torch.zeros(1, 80, 10)
    b = torch.ones(1, 80, 10) * 2.0
    assert pytest.approx(compute_mel_l1(a, b), rel=1e-6) == 2.0


def test_neural_vocoder_v5_and_clean_waveform():
    voc_v5 = NeuralVocoderV5(n_mels=80, upsample_rates=(8, 8, 2, 2), upsample_initial_channel=64)
    mel = torch.randn(1, 80, 8)
    wav = voc_v5(mel)
    assert wav.shape == (1, 8 * 256)
    cleaned = clean_waveform(wav + 0.2, sample_rate=22050)
    assert abs(float(cleaned.mean().item())) < 1e-3
    assert float(cleaned.abs().max().item()) <= 0.851


def test_attention_tts_phoneme_v5_mode():
    tts_v5 = AttentionTTSModel(use_phonemes=True, enc_dim=64, dec_dim=64, prenet_dim=32, attn_dim=32)
    wav = tts_v5.synthesize("It costs $5 at 3:30 pm.", max_steps=16)
    assert wav.ndim == 2
    assert wav.shape[0] == 1
    assert wav.shape[1] > 0

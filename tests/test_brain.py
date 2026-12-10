"""Tests for Phase 4: SVA-Brain Custom Transformer Decoder LLM."""

from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from models.brain import SVABrainLM, generate_text
from models.brain.train import load_checkpoint, save_checkpoint, train
from tokenizer.tokenizer import BPETokenizer


def _small_config(vocab_size: int = 128) -> dict:
    return {
        "vocab_size": vocab_size,
        "n_layers": 2,
        "n_heads": 4,
        "d_model": 64,
        "d_ff": 128,
        "max_seq_len": 64,
        "dropout": 0.0,
    }


def test_default_config_and_parameter_scale() -> None:
    config_path = Path("configs/brain_config.yaml")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model = SVABrainLM(config)
    assert model.num_parameters() >= 10_000_000


def test_forward_pass_shapes_and_causal_masking() -> None:
    torch.manual_seed(42)
    cfg = _small_config(vocab_size=64)
    model = SVABrainLM(cfg)
    model.eval()

    x = torch.randint(0, cfg["vocab_size"], (2, 12))
    targets = torch.randint(0, cfg["vocab_size"], (2, 12))

    logits, loss = model(x, targets)
    assert logits.shape == (2, 12, cfg["vocab_size"])
    assert loss is not None and loss.ndim == 0

    logits_no_target, loss_no_target = model(x)
    assert logits_no_target.shape == (2, 12, cfg["vocab_size"])
    assert loss_no_target is None

    # Perturbing future tokens (positions >= 5) must not affect logits at positions < 5
    x_perturbed = x.clone()
    x_perturbed[:, 5:] = (x_perturbed[:, 5:] + 1) % cfg["vocab_size"]
    logits_perturbed, _ = model(x_perturbed)

    assert torch.allclose(logits[:, :5, :], logits_perturbed[:, :5, :], atol=1e-5)


def test_smoke_training_with_bpe_tokenizer() -> None:
    torch.manual_seed(7)
    corpus = [
        "hello world this is a small voice assistant",
        "the quick brown fox jumps over the lazy dog",
        "custom transformer decoder language model training",
    ]
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=80)

    tokens = []
    for line in corpus * 4:
        tokens.extend(tokenizer.encode(line))

    seq_len = 16
    xs, ys = [], []
    for i in range(0, len(tokens) - seq_len - 1, 4):
        xs.append(tokens[i : i + seq_len])
        ys.append(tokens[i + 1 : i + 1 + seq_len])

    dataset = TensorDataset(
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = SVABrainLM(_small_config(vocab_size=tokenizer.vocab_size))
    history = train(
        model,
        train_loader=loader,
        epochs=6,
        lr=3e-3,
        grad_clip=1.0,
        device="cpu",
    )

    assert len(history["train_losses"]) == 6
    assert history["train_losses"][-1] < history["train_losses"][0]


def test_generate_text_output() -> None:
    torch.manual_seed(123)
    tokenizer = BPETokenizer()
    tokenizer.train(["hello world", "voice assistant"], vocab_size=64)

    model = SVABrainLM(_small_config(vocab_size=tokenizer.vocab_size))
    out = generate_text(
        model,
        tokenizer,
        prompt="hello",
        max_new_tokens=8,
        temperature=0.8,
        top_k=10,
    )
    assert isinstance(out, str)
    assert len(out) > 0


def test_checkpoint_save_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = _small_config(vocab_size=64)
    model = SVABrainLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randint(0, cfg["vocab_size"], (1, 10))
    model.eval()
    with torch.no_grad():
        expected_logits, _ = model(x)

    ckpt_path = tmp_path / "brain_ckpt.pt"
    save_checkpoint(model, optimizer, epoch=3, loss=1.23, path=ckpt_path, config=cfg)

    restored = SVABrainLM(cfg)
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=3e-4)
    meta = load_checkpoint(ckpt_path, restored, restored_opt, map_location="cpu")

    assert meta["epoch"] == 3
    assert abs(meta["loss"] - 1.23) < 1e-6

    restored.eval()
    with torch.no_grad():
        actual_logits, _ = restored(x)

    assert torch.allclose(expected_logits, actual_logits, atol=1e-6)

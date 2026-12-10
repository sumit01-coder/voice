"""Training, evaluation, and checkpointing utilities for SVA-Brain."""

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_perplexity(loss_value: float) -> float:
    """Convert cross-entropy loss to perplexity, clamped to avoid overflow."""
    return math.exp(min(loss_value, 20.0))


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    loss: float,
    path: str | Path,
    config: Any = None,
) -> Path:
    """Save model, optimizer, and metadata to a checkpoint file."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "loss": float(loss),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if config is not None:
        payload["config"] = config
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load model and optional optimizer state from a checkpoint file."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    steps = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1

    return total_loss / max(steps, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluate model on a validation dataloader and return mean loss."""
    model.eval()
    total_loss = 0.0
    steps = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        total_loss += float(loss.item())
        steps += 1

    return total_loss / max(steps, 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    epochs: int = 10,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    checkpoint_dir: str | Path | None = None,
    device: str | torch.device | None = None,
) -> dict[str, list[float]]:
    """Train `model` with AdamW, gradient clipping, perplexity logging, and checkpoints."""
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(target_device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    history: dict[str, list[float]] = {
        "train_losses": [],
        "train_perplexities": [],
        "val_losses": [],
        "val_perplexities": [],
    }

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, target_device, grad_clip=grad_clip
        )
        train_ppl = compute_perplexity(train_loss)
        history["train_losses"].append(train_loss)
        history["train_perplexities"].append(train_ppl)

        log_msg = (
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | train_ppl={train_ppl:.2f}"
        )

        if val_loader is not None:
            val_loss = evaluate(model, val_loader, target_device)
            val_ppl = compute_perplexity(val_loss)
            history["val_losses"].append(val_loss)
            history["val_perplexities"].append(val_ppl)
            log_msg += f" | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}"

            if checkpoint_dir is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_loss,
                    Path(checkpoint_dir) / "best.pt",
                    config=getattr(model, "config", None),
                )
        elif checkpoint_dir is not None:
            save_checkpoint(
                model,
                optimizer,
                epoch,
                train_loss,
                Path(checkpoint_dir) / "last.pt",
                config=getattr(model, "config", None),
            )

        print(log_msg)

    return history

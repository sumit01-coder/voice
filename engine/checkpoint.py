from __future__ import annotations
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Union
from .layers import Module
from .optimizers import Optimizer


def save_checkpoint(
    model: Module,
    optimizer: Optional[Optimizer],
    path: Union[str, Path],
) -> None:
    """Save model parameters and optimizer state to a checkpoint file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "params": [p.data.copy() for p in model.parameters()],
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(
    model: Module,
    optimizer: Optional[Optimizer],
    path: Union[str, Path],
) -> None:
    """Load model parameters and optimizer state from a checkpoint file."""
    with open(path, "rb") as f:
        payload = pickle.load(f)

    model_params = model.parameters()
    saved_params = payload["params"]
    if len(model_params) != len(saved_params):
        raise ValueError(
            f"Parameter count mismatch: model has {len(model_params)}, checkpoint has {len(saved_params)}"
        )

    for p, saved in zip(model_params, saved_params):
        if p.shape != saved.shape:
            raise ValueError(f"Shape mismatch: expected {p.shape}, got {saved.shape}")
        p.data = saved.copy()

    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])

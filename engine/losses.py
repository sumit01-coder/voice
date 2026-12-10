from __future__ import annotations
import numpy as np
from typing import Union
from .layers import Module
from .tensor import Tensor, ArrayLike


class MSELoss(Module):
    """Mean Squared Error loss."""

    def forward(self, pred: Tensor, target: Union[Tensor, ArrayLike]) -> Tensor:
        target_t = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
        diff = pred - target_t
        return (diff ** 2).mean()


class CrossEntropyLoss(Module):
    """Cross-entropy loss combining log-softmax and NLL loss."""

    def forward(self, logits: Tensor, targets: Union[Tensor, np.ndarray, list]) -> Tensor:
        targets_arr = targets.data if isinstance(targets, Tensor) else np.asarray(targets)

        shifted = logits.data - np.max(logits.data, axis=-1, keepdims=True)
        exp_x = np.exp(shifted)
        sum_exp = np.sum(exp_x, axis=-1, keepdims=True)
        log_probs = shifted - np.log(sum_exp)
        probs = exp_x / sum_exp

        if targets_arr.ndim == logits.ndim - 1:
            indices = targets_arr.astype(np.int64)
            flat_log_probs = log_probs.reshape(-1, logits.shape[-1])
            flat_indices = indices.reshape(-1)
            n = flat_indices.shape[0]
            loss_val = -np.mean(flat_log_probs[np.arange(n), flat_indices])

            one_hot = np.zeros_like(flat_log_probs)
            one_hot[np.arange(n), flat_indices] = 1.0
            one_hot = one_hot.reshape(logits.shape)
        elif targets_arr.shape == logits.shape:
            n = logits.size // logits.shape[-1]
            loss_val = -np.sum(targets_arr * log_probs) / n
            one_hot = targets_arr
        else:
            raise ValueError(
                f"Incompatible shapes for CrossEntropyLoss: logits {logits.shape}, targets {targets_arr.shape}"
            )

        out = Tensor(
            np.array(loss_val, dtype=np.float64),
            requires_grad=logits.requires_grad,
            _children=(logits,),
            _op="cross_entropy",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            logits._accumulate_grad(out.grad * (probs - one_hot) / float(n))

        out._backward = _backward
        return out

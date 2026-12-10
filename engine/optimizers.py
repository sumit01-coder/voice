from __future__ import annotations
import numpy as np
from typing import Any, Dict, Iterable, List, Tuple
from .tensor import Tensor


class Optimizer:
    """Base class for optimizers."""

    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        self.params: List[Tensor] = list(params)
        self.lr = lr
        self.state: Dict[int, Dict[str, Any]] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError

    def state_dict(self) -> Dict[str, Any]:
        return {
            "lr": self.lr,
            "state": {k: {sk: (sv.copy() if isinstance(sv, np.ndarray) else sv) for sk, sv in v.items()} for k, v in self.state.items()},
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.lr = state_dict["lr"]
        self.state = {
            int(k): {sk: (sv.copy() if isinstance(sv, np.ndarray) else sv) for sk, sv in v.items()}
            for k, v in state_dict["state"].items()
        }


class SGD(Optimizer):
    """Stochastic Gradient Descent with optional momentum and weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay

    def step(self) -> None:
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if self.weight_decay != 0.0:
                grad = grad + self.weight_decay * p.data
            if self.momentum != 0.0:
                st = self.state.setdefault(idx, {})
                buf = st.get("momentum_buffer")
                if buf is None:
                    buf = grad.copy()
                else:
                    buf = self.momentum * buf + grad
                st["momentum_buffer"] = buf
                grad = buf
            p.data = p.data - self.lr * grad


class Adam(Optimizer):
    """Adam optimizer."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay

    def step(self) -> None:
        beta1, beta2 = self.betas
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if self.weight_decay != 0.0:
                grad = grad + self.weight_decay * p.data

            st = self.state.setdefault(idx, {})
            if "step" not in st:
                st["step"] = 0
                st["m"] = np.zeros_like(p.data)
                st["v"] = np.zeros_like(p.data)

            st["step"] += 1
            t = st["step"]
            st["m"] = beta1 * st["m"] + (1.0 - beta1) * grad
            st["v"] = beta2 * st["v"] + (1.0 - beta2) * (grad ** 2)

            m_hat = st["m"] / (1.0 - beta1 ** t)
            v_hat = st["v"] / (1.0 - beta2 ** t)
            p.data = p.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Optimizer):
    """AdamW optimizer with decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params, lr)
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay

    def step(self) -> None:
        beta1, beta2 = self.betas
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad

            st = self.state.setdefault(idx, {})
            if "step" not in st:
                st["step"] = 0
                st["m"] = np.zeros_like(p.data)
                st["v"] = np.zeros_like(p.data)

            st["step"] += 1
            t = st["step"]

            if self.weight_decay != 0.0:
                p.data = p.data * (1.0 - self.lr * self.weight_decay)

            st["m"] = beta1 * st["m"] + (1.0 - beta1) * grad
            st["v"] = beta2 * st["v"] + (1.0 - beta2) * (grad ** 2)

            m_hat = st["m"] / (1.0 - beta1 ** t)
            v_hat = st["v"] / (1.0 - beta2 ** t)
            p.data = p.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

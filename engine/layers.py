from __future__ import annotations
import numpy as np
from typing import Any, List, Optional, Tuple, Union
from .tensor import Tensor


class Module:
    """Base class for all neural network modules."""

    def parameters(self) -> List[Tensor]:
        params: List[Tensor] = []
        seen: set[int] = set()

        def _collect(obj: Any) -> None:
            if isinstance(obj, Tensor):
                if obj.requires_grad and id(obj) not in seen:
                    seen.add(id(obj))
                    params.append(obj)
            elif isinstance(obj, Module):
                for attr in obj.__dict__.values():
                    _collect(attr)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _collect(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _collect(item)

        for attr in self.__dict__.values():
            _collect(attr)
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


class Linear(Module):
    """Fully connected linear layer: y = x @ W + b."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        self.in_features = in_features
        self.out_features = out_features
        scale = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            np.random.randn(in_features, out_features) * scale,
            requires_grad=True,
        )
        self.bias: Optional[Tensor] = (
            Tensor(np.zeros(out_features, dtype=np.float64), requires_grad=True)
            if bias
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    """Rectified Linear Unit activation."""

    def forward(self, x: Tensor) -> Tensor:
        out = Tensor(
            np.maximum(0.0, x.data),
            requires_grad=x.requires_grad,
            _children=(x,),
            _op="relu",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            x._accumulate_grad(out.grad * (x.data > 0))

        out._backward = _backward
        return out


class GELU(Module):
    """Gaussian Error Linear Unit (tanh approximation)."""

    def forward(self, x: Tensor) -> Tensor:
        c = np.sqrt(2.0 / np.pi)
        x_data = x.data
        u = c * (x_data + 0.044715 * (x_data ** 3))
        tanh_u = np.tanh(u)
        out_data = 0.5 * x_data * (1.0 + tanh_u)
        out = Tensor(
            out_data,
            requires_grad=x.requires_grad,
            _children=(x,),
            _op="gelu",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            sech2_u = 1.0 - tanh_u ** 2
            du_dx = c * (1.0 + 3.0 * 0.044715 * (x_data ** 2))
            dgelu = 0.5 * (1.0 + tanh_u) + 0.5 * x_data * sech2_u * du_dx
            x._accumulate_grad(out.grad * dgelu)

        out._backward = _backward
        return out


class Softmax(Module):
    """Numerically stable Softmax along a specified axis."""

    def __init__(self, axis: int = -1) -> None:
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        shifted = x.data - np.max(x.data, axis=self.axis, keepdims=True)
        exp_x = np.exp(shifted)
        probs = exp_x / np.sum(exp_x, axis=self.axis, keepdims=True)
        out = Tensor(
            probs,
            requires_grad=x.requires_grad,
            _children=(x,),
            _op="softmax",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            dot = np.sum(out.grad * probs, axis=self.axis, keepdims=True)
            x._accumulate_grad(probs * (out.grad - dot))

        out._backward = _backward
        return out


class LayerNorm(Module):
    """Layer Normalization over the last dimension(s)."""

    def __init__(self, normalized_shape: Union[int, Tuple[int, ...]], eps: float = 1e-5) -> None:
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.gamma = Tensor(np.ones(self.normalized_shape, dtype=np.float64), requires_grad=True)
        self.beta = Tensor(np.zeros(self.normalized_shape, dtype=np.float64), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        axes = tuple(range(x.ndim - len(self.normalized_shape), x.ndim))
        mean = np.mean(x.data, axis=axes, keepdims=True)
        var = np.var(x.data, axis=axes, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x.data - mean) * inv_std
        out_data = self.gamma.data * x_hat + self.beta.data

        req = x.requires_grad or self.gamma.requires_grad or self.beta.requires_grad
        out = Tensor(
            out_data,
            requires_grad=req,
            _children=(x, self.gamma, self.beta),
            _op="layernorm",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            grad_out = out.grad
            if self.gamma.requires_grad:
                self.gamma._accumulate_grad(grad_out * x_hat)
            if self.beta.requires_grad:
                self.beta._accumulate_grad(grad_out)
            if x.requires_grad:
                n = 1
                for ax in axes:
                    n *= x.shape[ax]
                dx_hat = grad_out * self.gamma.data
                sum_dx_hat = np.sum(dx_hat, axis=axes, keepdims=True)
                sum_dx_hat_x_hat = np.sum(dx_hat * x_hat, axis=axes, keepdims=True)
                dx = (inv_std / n) * (n * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_x_hat)
                x._accumulate_grad(dx)

        out._backward = _backward
        return out

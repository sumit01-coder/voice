from __future__ import annotations
import numpy as np
from typing import Callable, Iterable, Optional, Sequence, Tuple, Union

ArrayLike = Union[np.ndarray, float, int, Sequence]


def _ensure_array(data: ArrayLike, dtype=np.float64) -> np.ndarray:
    if isinstance(data, np.ndarray):
        if np.issubdtype(data.dtype, np.floating):
            return data.astype(dtype, copy=False)
        return data.astype(dtype)
    return np.array(data, dtype=dtype)


def _unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Sum out broadcasted dimensions so grad matches target_shape."""
    if grad.shape == target_shape:
        return grad
    # Remove leading dimensions added by broadcasting
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    # Sum over dimensions where target_shape had size 1
    for i, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    """Lightweight reverse-mode autograd Tensor backed by NumPy."""

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        self.data: np.ndarray = _ensure_array(data)
        self.requires_grad: bool = requires_grad
        self.grad: Optional[np.ndarray] = None
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Tensor] = set(_children)
        self._op: str = _op

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        grad = _unbroadcast(grad, self.shape)
        if self.grad is None:
            self.grad = grad.copy()
        else:
            self.grad = self.grad + grad

    def backward(self, grad: Optional[ArrayLike] = None) -> None:
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a Tensor with requires_grad=False")

        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def build_topo(v: Tensor) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar Tensors")
            self.grad = np.ones_like(self.data)
        else:
            self.grad = _ensure_array(grad, dtype=self.data.dtype)

        for v in reversed(topo):
            v._backward()

    @staticmethod
    def _wrap(other: Union["Tensor", ArrayLike]) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)

    def __add__(self, other: Union["Tensor", ArrayLike]) -> "Tensor":
        other_t = self._wrap(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data + other_t.data, requires_grad=req, _children=(self, other_t), _op="+")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad)
            other_t._accumulate_grad(out.grad)

        out._backward = _backward
        return out

    def __radd__(self, other: ArrayLike) -> "Tensor":
        return self.__add__(other)

    def __neg__(self) -> "Tensor":
        out = Tensor(-self.data, requires_grad=self.requires_grad, _children=(self,), _op="neg")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(-out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other: Union["Tensor", ArrayLike]) -> "Tensor":
        other_t = self._wrap(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data - other_t.data, requires_grad=req, _children=(self, other_t), _op="-")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad)
            other_t._accumulate_grad(-out.grad)

        out._backward = _backward
        return out

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return self._wrap(other).__sub__(self)

    def __mul__(self, other: Union["Tensor", ArrayLike]) -> "Tensor":
        other_t = self._wrap(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data * other_t.data, requires_grad=req, _children=(self, other_t), _op="*")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad * other_t.data)
            other_t._accumulate_grad(out.grad * self.data)

        out._backward = _backward
        return out

    def __rmul__(self, other: ArrayLike) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: Union["Tensor", ArrayLike]) -> "Tensor":
        other_t = self._wrap(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data / other_t.data, requires_grad=req, _children=(self, other_t), _op="/")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad / other_t.data)
            other_t._accumulate_grad(-out.grad * self.data / (other_t.data ** 2))

        out._backward = _backward
        return out

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return self._wrap(other).__truediv__(self)

    def __pow__(self, power: Union[int, float]) -> "Tensor":
        if not isinstance(power, (int, float)):
            raise TypeError("Power must be an int or float")
        out = Tensor(self.data ** power, requires_grad=self.requires_grad, _children=(self,), _op=f"**{power}")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad * (power * (self.data ** (power - 1))))

        out._backward = _backward
        return out

    def __matmul__(self, other: Union["Tensor", ArrayLike]) -> "Tensor":
        other_t = self._wrap(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data @ other_t.data, requires_grad=req, _children=(self, other_t), _op="@")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                if self.ndim == 1 and other_t.ndim == 1:
                    self._accumulate_grad(out.grad * other_t.data)
                elif other_t.ndim == 1:
                    self._accumulate_grad(np.outer(out.grad, other_t.data))
                else:
                    self._accumulate_grad(out.grad @ np.swapaxes(other_t.data, -1, -2))
            if other_t.requires_grad:
                if self.ndim == 1 and other_t.ndim == 1:
                    other_t._accumulate_grad(out.grad * self.data)
                elif self.ndim == 1:
                    other_t._accumulate_grad(np.outer(self.data, out.grad))
                else:
                    other_t._accumulate_grad(np.swapaxes(self.data, -1, -2) @ out.grad)

        out._backward = _backward
        return out

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        out_data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="sum")

        def _backward() -> None:
            if out.grad is None:
                return
            grad = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                for ax in sorted(a % self.ndim for a in axes):
                    grad = np.expand_dims(grad, axis=ax)
            self._accumulate_grad(np.broadcast_to(grad, self.shape).copy())

        out._backward = _backward
        return out

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            denom = self.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            denom = 1
            for ax in axes:
                denom *= self.shape[ax]
        return self.sum(axis=axis, keepdims=keepdims) / float(denom)

    def reshape(self, *shape: Union[int, Tuple[int, ...]]) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target_shape = tuple(shape[0])
        else:
            target_shape = tuple(shape)  # type: ignore[assignment]
        out = Tensor(self.data.reshape(target_shape), requires_grad=self.requires_grad, _children=(self,), _op="reshape")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    @property
    def T(self) -> "Tensor":
        out = Tensor(self.data.T, requires_grad=self.requires_grad, _children=(self,), _op="T")

        def _backward() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad.T)

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

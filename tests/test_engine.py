import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure d:\voice is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import (
    Tensor,
    Module,
    Linear,
    ReLU,
    GELU,
    Softmax,
    LayerNorm,
    MSELoss,
    CrossEntropyLoss,
    SGD,
    Adam,
    AdamW,
    save_checkpoint,
    load_checkpoint,
)


def numerical_gradient(fn, x: Tensor, eps: float = 1e-6) -> np.ndarray:
    """Compute central finite-difference gradient of scalar-valued fn(x) w.r.t. x."""
    grad = np.zeros_like(x.data, dtype=np.float64)
    it = np.nditer(x.data, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x.data[idx]

        x.data[idx] = orig + eps
        pos = fn(x).data.item()

        x.data[idx] = orig - eps
        neg = fn(x).data.item()

        x.data[idx] = orig
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def test_tensor_basic_ops_grad():
    rng = np.random.default_rng(42)
    a = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    b = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    c = Tensor(rng.normal(size=(1, 4)), requires_grad=True)  # broadcast

    def fn(x):
        return (((x + b) * c - 0.5) / (b * b + 1.0)).sum()

    out = fn(a)
    out.backward()
    num_grad = numerical_gradient(fn, a)
    np.testing.assert_allclose(a.grad, num_grad, rtol=1e-5, atol=1e-6)


def test_tensor_matmul_reshape_transpose_mean_grad():
    rng = np.random.default_rng(7)
    a = Tensor(rng.normal(size=(2, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=(4, 3)), requires_grad=True)

    def fn(x):
        y = x @ b.T
        z = y.reshape(4, 2)
        return z.mean()

    out = fn(a)
    out.backward()
    num_grad = numerical_gradient(fn, a)
    np.testing.assert_allclose(a.grad, num_grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layer_cls", [ReLU, GELU, Softmax])
def test_activation_grads(layer_cls):
    rng = np.random.default_rng(123)
    # Avoid 0.0 for ReLU kink
    x_data = rng.normal(size=(3, 5))
    x_data[np.abs(x_data) < 0.1] = 0.5
    x = Tensor(x_data, requires_grad=True)
    weights = rng.normal(size=(3, 5))
    layer = layer_cls()

    def fn(inp):
        return (layer(inp) * weights).sum()

    out = fn(x)
    out.backward()
    num_grad = numerical_gradient(fn, x)
    np.testing.assert_allclose(x.grad, num_grad, rtol=1e-5, atol=1e-6)


def test_linear_and_layernorm_grads():
    rng = np.random.default_rng(99)
    x = Tensor(rng.normal(size=(4, 6)), requires_grad=True)
    linear = Linear(6, 5)
    ln = LayerNorm(5)
    weights = rng.normal(size=(4, 5))

    def fn(inp):
        return (ln(linear(inp)) * weights).sum()

    out = fn(x)
    out.backward()
    num_grad = numerical_gradient(fn, x)
    np.testing.assert_allclose(x.grad, num_grad, rtol=1e-5, atol=1e-6)


def test_losses_grads():
    rng = np.random.default_rng(11)
    logits = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    targets_idx = np.array([0, 2, 1, 2])
    ce = CrossEntropyLoss()

    def fn_ce(inp):
        return ce(inp, targets_idx)

    loss_ce = fn_ce(logits)
    loss_ce.backward()
    num_grad_ce = numerical_gradient(fn_ce, logits)
    np.testing.assert_allclose(logits.grad, num_grad_ce, rtol=1e-5, atol=1e-6)

    pred = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    target = rng.normal(size=(4, 3))
    mse = MSELoss()

    def fn_mse(inp):
        return mse(inp, target)

    loss_mse = fn_mse(pred)
    loss_mse.backward()
    num_grad_mse = numerical_gradient(fn_mse, pred)
    np.testing.assert_allclose(pred.grad, num_grad_mse, rtol=1e-5, atol=1e-6)


class XORMLP(Module):
    def __init__(self) -> None:
        self.fc1 = Linear(2, 16)
        self.act = GELU()
        self.fc2 = Linear(16, 2)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


def test_xor_training():
    np.random.seed(42)
    X = Tensor(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    y = np.array([0, 1, 1, 0])

    model = XORMLP()
    criterion = CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=0.05, weight_decay=0.0)

    initial_loss = criterion(model(X), y).data.item()
    final_loss = initial_loss

    for _ in range(300):
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        final_loss = loss.data.item()

    preds = np.argmax(model(X).data, axis=-1)
    acc = np.mean(preds == y)

    assert final_loss < initial_loss * 0.1
    assert acc == 1.0


def test_checkpoint_round_trip(tmp_path):
    np.random.seed(0)
    model = XORMLP()
    optimizer = Adam(model.parameters(), lr=0.01)
    X = Tensor(np.array([[0.0, 1.0], [1.0, 0.0]]))
    y = np.array([1, 1])
    criterion = CrossEntropyLoss()

    # Run a few steps so optimizer state is populated
    for _ in range(5):
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()

    expected_out = model(X).data.copy()
    ckpt_path = tmp_path / "model.ckpt"
    save_checkpoint(model, optimizer, ckpt_path)

    # Create fresh model & optimizer and load
    model2 = XORMLP()
    optimizer2 = Adam(model2.parameters(), lr=0.999)
    load_checkpoint(model2, optimizer2, ckpt_path)

    np.testing.assert_allclose(model2(X).data, expected_out)
    assert optimizer2.lr == pytest.approx(0.01)
    assert len(optimizer2.state) == len(optimizer.state)
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        np.testing.assert_allclose(p1.data, p2.data)

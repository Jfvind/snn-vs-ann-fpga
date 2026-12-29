"""Tests for SNN model, quantization, and bit-exact integer golden model."""

import numpy as np
import pytest

from common import datasets, encoding, paths
from snn.golden import snn_forward_golden
from snn.quantize import quantize_snn
from snn.train import evaluate_float_snn, evaluate_golden_snn, train_snn_model


@pytest.mark.parametrize("reset_mech", ["subtract", "zero"])
def test_snn_golden_leak_fire_reset_and_activity(reset_mech):
    # 2 inputs -> 2 neurons, threshold = 10, leak_shift = 3
    w1 = np.array([[6, 6], [-2, 0]], dtype=np.int64)
    spk_in = np.array(
        [
            [1, 1],  # t=0: V0 = 0 + 12 = 12 >= 10 -> fire! reset: 2 (subtract) or 0 (zero)
            [0, 0],  # t=1: V0 = 2 - (2>>3)=2 (subtract) or 0 (zero)
        ],
        dtype=np.uint8,
    )
    trace = snn_forward_golden(spk_in, [w1], thresholds=[10], leak_shift=3, reset_mechanism=reset_mech)
    assert trace.spikes[0][0, 0] == 1
    assert trace.spikes[0][0, 1] == 0
    assert int(trace.activity) == 2 * 2  # 2 input spikes at t=0 * 2 output neurons
    assert int(trace.preds) == 0
    if reset_mech == "subtract":
        assert trace.membranes[0][0, 0] == 2
        assert trace.membranes[0][1, 0] == 2
    else:
        assert trace.membranes[0][0, 0] == 0
        assert trace.membranes[0][1, 0] == 0


def test_snn_golden_negative_membrane_arithmetic_shift():
    # Verify V -= V >> 3 uses arithmetic right shift (floor) on negative values
    w1 = np.array([[-5], [0]], dtype=np.int64)
    spk_in = np.array([[1], [0]], dtype=np.uint8)
    trace = snn_forward_golden(spk_in, [w1], thresholds=[10], leak_shift=3, reset_mechanism="subtract")
    # t=0: V0 = -5; t=1: V0 = -5 - (-5 >> 3) = -5 - (-1) = -4
    assert trace.membranes[0][0, 0] == -5
    assert trace.membranes[0][1, 0] == -4


def test_snn_tiny_train_quantize_and_golden():
    rng = np.random.default_rng(1)
    x_img = rng.integers(0, 256, size=(64, 16), dtype=np.uint8)
    y = np.argmax(x_img[:, :4], axis=1).astype(np.int64)
    x_spk = encoding.rate_encode_lfsr(x_img, timesteps=8, seed=0xACE1)

    model = train_snn_model(x_spk, y, layers=[16, 8, 4], leak_shift=3, epochs=25, batch_size=16, lr=0.02, seed=0)
    float_acc = evaluate_float_snn(model, x_spk, y)
    qsnn = quantize_snn(model, weight_bits=8, leak_shift=3)
    quant_acc = evaluate_golden_snn(qsnn, x_spk, y)

    assert float_acc >= 0.65
    assert abs(float_acc - quant_acc) <= 0.15


@pytest.mark.data
def test_snn_mnist_quick_train_if_present():
    if not (paths.data_dir() / "MNIST").exists():
        pytest.skip("MNIST not downloaded")
    x_tr, y_tr = datasets.load_mnist(train=True)
    x_te, y_te = datasets.load_mnist(train=False)

    spk_tr = encoding.rate_encode_lfsr(x_tr[:3000], timesteps=10, seed=0xACE1)
    spk_te = encoding.rate_encode_lfsr(x_te[:500], timesteps=10, seed=0xACE1)

    model = train_snn_model(spk_tr, y_tr[:3000], layers=[784, 128, 10], leak_shift=3, epochs=3, lr=2e-3)
    float_acc = evaluate_float_snn(model, spk_te, y_te[:500])
    qsnn = quantize_snn(model, weight_bits=8, leak_shift=3)
    quant_acc = evaluate_golden_snn(qsnn, spk_te, y_te[:500])

    assert float_acc >= 0.80
    assert abs(float_acc - quant_acc) <= 0.05


@pytest.mark.data
def test_snn_nmnist_quick_train_if_present():
    if not (paths.data_dir() / "NMNIST").exists():
        pytest.skip("N-MNIST not downloaded")
    x_tr, y_tr = datasets.load_nmnist(train=True, timesteps=10, limit=1000)
    x_te, y_te = datasets.load_nmnist(train=False, timesteps=10, limit=200)

    model = train_snn_model(x_tr, y_tr, layers=[784, 128, 10], leak_shift=3, epochs=3, lr=2e-3)
    float_acc = evaluate_float_snn(model, x_te, y_te)
    qsnn = quantize_snn(model, weight_bits=8, leak_shift=3)
    quant_acc = evaluate_golden_snn(qsnn, x_te, y_te)

    assert float_acc >= 0.50
    assert abs(float_acc - quant_acc) <= 0.10

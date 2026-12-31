"""Tests for ANN model, quantization, and bit-exact integer golden model."""

import numpy as np
import pytest
import torch

from ann.golden import ann_forward_golden
from ann.model import MLP
from ann.quantize import quantize_ann, quantize_multiplier
from ann.train import evaluate_float_ann, evaluate_golden_ann, train_ann_model
from common import datasets, paths


def test_quantize_multiplier_accuracy():
    for scale in [0.001, 0.05, 0.375, 1.5]:
        m, s = quantize_multiplier(scale, m_bits=16)
        assert 0 < m <= 32767
        approx = m / (1 << s)
        assert abs(approx - scale) / scale < 1e-3


def test_ann_golden_matches_spec_arithmetic():
    # 1 hidden layer (2 -> 2 -> 2), manual weights
    w1 = np.array([[2, -1], [0, 3]], dtype=np.int64)
    w2 = np.array([[1, 2], [-1, 1]], dtype=np.int64)
    x = np.array([10, 5], dtype=np.uint8)
    # acc1 = [15, 15]; requant (acc * 3) >> 4 -> [2, 2]
    # acc2 = [1*2 + 2*2, -1*2 + 1*2] = [6, 0] -> argmax = 0
    trace = ann_forward_golden(x, [w1, w2], requant_m=[3], requant_s=[4])
    assert list(trace.accs[0]) == [15, 15]
    assert list(trace.acts[0]) == [2, 2]
    assert list(trace.accs[1]) == [6, 0]
    assert int(trace.preds) == 0
    assert trace.activity == (2 * 2 + 2 * 2)


def test_ann_golden_tie_goes_to_lowest_index():
    w1 = np.array([[1, 1], [1, 1], [0, 0]], dtype=np.int64)
    x = np.array([5, 5], dtype=np.uint8)
    trace = ann_forward_golden(x, [w1], requant_m=[], requant_s=[])
    assert int(trace.preds) == 0


def test_ann_tiny_train_quantize_and_golden():
    rng = np.random.default_rng(7)
    x = rng.integers(0, 256, size=(64, 16), dtype=np.uint8)
    # Separable synthetic target based on first 4 pixels
    y = np.argmax(x[:, :4], axis=1).astype(np.int64)

    model = train_ann_model(x, y, layers=[16, 8, 4], epochs=20, batch_size=16, lr=0.02, seed=0)
    float_acc = evaluate_float_ann(model, x, y)
    qann = quantize_ann(model, calib_x_uint8=x)
    quant_acc = evaluate_golden_ann(qann, x, y)

    assert float_acc >= 0.70
    assert abs(float_acc - quant_acc) <= 0.15


def test_ann_qat_configurable_bitwidth():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 256, size=(64, 16), dtype=np.uint8)
    y = np.argmax(x[:, :4], axis=1).astype(np.int64)

    model = train_ann_model(
        x, y, layers=[16, 8, 4], epochs=20, batch_size=16, lr=0.02, seed=0,
        weight_bits=4, activation_bits=4, qat=True,
    )
    float_acc = evaluate_float_ann(model, x, y)
    qann = quantize_ann(model, calib_x_uint8=x, weight_bits=4, activation_bits=4)
    assert np.all(np.abs(qann.weights_q[0]) <= 7)
    quant_acc = evaluate_golden_ann(qann, x, y, activation_bits=4)

    assert float_acc >= 0.65
    assert abs(float_acc - quant_acc) <= 0.20


@pytest.mark.data
def test_ann_mnist_quick_train_if_present():
    if not (paths.data_dir() / "MNIST").exists():
        pytest.skip("MNIST not downloaded")
    x_train, y_train = datasets.load_mnist(train=True)
    x_test, y_test = datasets.load_mnist(train=False)

    # Quick 1-epoch smoke run on subset to verify pipeline end-to-end
    model = train_ann_model(x_train[:5000], y_train[:5000], layers=[784, 128, 10], epochs=2, lr=2e-3)
    float_acc = evaluate_float_ann(model, x_test[:1000], y_test[:1000])
    qann = quantize_ann(model, calib_x_uint8=x_train[:500])
    quant_acc = evaluate_golden_ann(qann, x_test[:1000], y_test[:1000])

    assert float_acc >= 0.85
    assert abs(float_acc - quant_acc) <= 0.02

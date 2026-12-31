"""Train and quantize the bias-free ANN on MNIST, then export weights and config.

Run from sw/:
    python -m ann.train --epochs 10 --export
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ann.golden import ann_forward_golden
from ann.model import MLP
from ann.quantize import QuantizedANN, quantize_ann
from common import config as cfg_mod
from common import datasets, export, paths


def train_ann_model(
    x_train_uint8: np.ndarray,
    y_train: np.ndarray,
    layers: Sequence[int],
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
    weight_bits: int | None = 8,
    activation_bits: int | None = 8,
    qat: bool = True,
) -> MLP:
    """Train a bias-free MLP on uint8 [0, 255] inputs, with QAT enabled by default."""
    torch.manual_seed(seed)
    model = MLP(
        layers,
        weight_bits=weight_bits if qat else None,
        activation_bits=activation_bits if qat else None,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    ds = TensorDataset(
        torch.from_numpy(x_train_uint8.astype(np.float32) / 255.0),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate_float_ann(model: MLP, x_uint8: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    logits = model(torch.from_numpy(x_uint8.astype(np.float32) / 255.0))
    preds = logits.argmax(dim=-1).numpy()
    return float(np.mean(preds == y))


def evaluate_golden_ann(qann: QuantizedANN, x_uint8: np.ndarray, y: np.ndarray, activation_bits: int = 8) -> float:
    trace = ann_forward_golden(
        x_uint8,
        qann.weights_q,
        qann.requant_m,
        qann.requant_s,
        activation_bits=activation_bits,
    )
    return float(np.mean(trace.preds == y))


def main(argv=None) -> Tuple[float, float]:
    p = argparse.ArgumentParser(description="Train and quantize the ANN on MNIST.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-qat", action="store_true", help="Disable quantization-aware training")
    p.add_argument("--export", action="store_true", help="Write weights/*.hex and update config/network.json")
    p.add_argument("--weights-dir", type=Path, default=paths.REPO_ROOT / "weights")
    args = p.parse_args(argv)

    cfg = cfg_mod.load_config()
    common = cfg["common"]
    layers = common["layers"]
    input_size = common["input_size"]

    x_train, y_train = datasets.load_mnist(train=True, input_size=input_size)
    x_test, y_test = datasets.load_mnist(train=False, input_size=input_size)

    model = train_ann_model(
        x_train,
        y_train,
        layers=layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        weight_bits=common["weight_bits"],
        activation_bits=common["activation_bits"],
        qat=not args.no_qat,
    )
    float_acc = evaluate_float_ann(model, x_test, y_test)

    qann = quantize_ann(
        model,
        calib_x_uint8=x_train[:1000],
        weight_bits=common["weight_bits"],
        activation_bits=common["activation_bits"],
        requant_m_bits=cfg["ann"]["requant_m_bits"],
    )
    quant_acc = evaluate_golden_ann(qann, x_test, y_test, activation_bits=common["activation_bits"])

    print(f"ANN MNIST accuracy — float: {float_acc * 100:.2f}% | quantized/golden: {quant_acc * 100:.2f}%")

    if args.export:
        written = export.export_network_weights(
            qann.weights_q,
            out_dir=args.weights_dir,
            net="ann",
            num_pe=common["num_pe"],
            weight_bits=common["weight_bits"],
        )
        cfg_mod.update_export(
            "ann",
            {
                "weight_scale": qann.weight_scales,
                "requant_m": qann.requant_m,
                "requant_s": qann.requant_s,
            },
        )
        print(f"Exported {len(written)} weight file(s) to {args.weights_dir} and updated config/network.json")

    return float_acc, quant_acc


if __name__ == "__main__":
    main()

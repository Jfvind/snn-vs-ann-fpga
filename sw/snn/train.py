"""Train and quantize the bias-free SNN with snnTorch on MNIST or N-MNIST.

Run from sw/:
    python -m snn.train --dataset mnist --epochs 10 --export
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import config as cfg_mod
from common import datasets, encoding, export, paths
from snn.golden import snn_forward_golden
from snn.model import SNN
from snn.quantize import QuantizedSNN, quantize_snn


def train_snn_model(
    x_spikes: np.ndarray,
    y_train: np.ndarray,
    layers: Sequence[int],
    leak_shift: int = 3,
    reset_mechanism: str = "subtract",
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
) -> SNN:
    """Train a bias-free LIF SNN on (N, T, N_in) binary spike trains."""
    torch.manual_seed(seed)
    beta = 1.0 - (2.0 ** (-leak_shift))
    model = SNN(layers, beta=beta, threshold=1.0, reset_mechanism=reset_mechanism)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    ds = TensorDataset(
        torch.from_numpy(x_spikes.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            # xb: (B, T, N_in) -> time-major (T, B, N_in)
            xb_t = xb.permute(1, 0, 2)
            opt.zero_grad()
            out_spk, _ = model(xb_t)
            spk_counts = out_spk.sum(dim=0)
            loss = nn.functional.cross_entropy(spk_counts, yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate_float_snn(model: SNN, x_spikes: np.ndarray, y: np.ndarray, batch_size: int = 256) -> float:
    model.eval()
    correct = 0
    for start in range(0, len(y), batch_size):
        xb = torch.from_numpy(x_spikes[start : start + batch_size].astype(np.float32)).permute(1, 0, 2)
        out_spk, _ = model(xb)
        preds = out_spk.sum(dim=0).argmax(dim=-1).numpy()
        correct += int(np.sum(preds == y[start : start + batch_size]))
    return correct / len(y)


def evaluate_golden_snn(qsnn: QuantizedSNN, x_spikes: np.ndarray, y: np.ndarray, batch_size: int = 256) -> float:
    correct = 0
    for start in range(0, len(y), batch_size):
        trace = snn_forward_golden(
            x_spikes[start : start + batch_size],
            qsnn.weights_q,
            qsnn.thresholds,
            leak_shift=qsnn.leak_shift,
            reset_mechanism=qsnn.reset_mechanism,
        )
        correct += int(np.sum(trace.preds == y[start : start + batch_size]))
    return correct / len(y)


def _load_nmnist_binned(train: bool, timesteps: int, input_size: int, limit: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    import tonic

    ds = tonic.datasets.NMNIST(save_to=str(paths.data_dir()), train=train)
    n = len(ds) if limit is None else min(limit, len(ds))
    xs = np.empty((n, timesteps, input_size * input_size), dtype=np.uint8)
    ys = np.empty(n, dtype=np.int64)
    for idx in range(n):
        events, label = ds[idx]
        xs[idx] = datasets.bin_nmnist_events(events, timesteps=timesteps, input_size=input_size)
        ys[idx] = int(label)
    return xs, ys


def main(argv=None) -> Tuple[float, float]:
    p = argparse.ArgumentParser(description="Train and quantize the SNN on MNIST or N-MNIST.")
    p.add_argument("--dataset", choices=("mnist", "nmnist"), default="mnist")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="Optional sample cap for quick runs")
    p.add_argument("--export", action="store_true", help="Write weights/*.hex and update config/network.json")
    p.add_argument("--weights-dir", type=Path, default=paths.REPO_ROOT / "weights")
    args = p.parse_args(argv)

    cfg = cfg_mod.load_config()
    common = cfg["common"]
    snn_cfg = cfg["snn"]
    layers = common["layers"]
    input_size = common["input_size"]
    timesteps = snn_cfg["timesteps"]
    leak_shift = snn_cfg["leak_shift"]
    reset_mech = snn_cfg["reset"]
    lfsr_seed = snn_cfg["lfsr_seed"]

    if args.dataset == "mnist":
        x_tr_img, y_train = datasets.load_mnist(train=True, input_size=input_size)
        x_te_img, y_test = datasets.load_mnist(train=False, input_size=input_size)
        if args.limit is not None:
            x_tr_img, y_train = x_tr_img[: args.limit], y_train[: args.limit]
            x_te_img, y_test = x_te_img[: args.limit], y_test[: args.limit]
        x_train = encoding.rate_encode_lfsr(x_tr_img, timesteps=timesteps, seed=lfsr_seed)
        x_test = encoding.rate_encode_lfsr(x_te_img, timesteps=timesteps, seed=lfsr_seed)
    else:
        x_train, y_train = _load_nmnist_binned(train=True, timesteps=timesteps, input_size=input_size, limit=args.limit)
        x_test, y_test = _load_nmnist_binned(train=False, timesteps=timesteps, input_size=input_size, limit=args.limit)

    model = train_snn_model(
        x_train,
        y_train,
        layers=layers,
        leak_shift=leak_shift,
        reset_mechanism=reset_mech,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    float_acc = evaluate_float_snn(model, x_test, y_test)
    qsnn = quantize_snn(model, weight_bits=common["weight_bits"], leak_shift=leak_shift)
    quant_acc = evaluate_golden_snn(qsnn, x_test, y_test)

    print(f"SNN {args.dataset.upper()} accuracy — float: {float_acc * 100:.2f}% | quantized/golden: {quant_acc * 100:.2f}%")

    if args.export:
        written = export.export_network_weights(
            qsnn.weights_q,
            out_dir=args.weights_dir,
            net="snn",
            num_pe=common["num_pe"],
            weight_bits=common["weight_bits"],
        )
        cfg_mod.update_export(
            "snn",
            {
                "weight_scale": qsnn.weight_scales,
                "threshold": qsnn.thresholds,
            },
        )
        print(f"Exported {len(written)} weight file(s) to {args.weights_dir} and updated config/network.json")

    return float_acc, quant_acc


if __name__ == "__main__":
    main()

"""Bit-exact integer-only golden model for the ANN accelerator.

Matches docs/spec.md and FixedPoint.scala:
- Inputs: uint8 [0, 255]
- Weights: int8 [-127, 127]
- Hidden layers: acc = sum(w * x), out = clamp((acc * M) >> S, 0, 255)
- Output layer: skips requantization; argmax on acc (ties go to lowest index).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class ANNGoldenTrace:
    accs: List[np.ndarray]       # per-layer int64 accumulators (B, N_out)
    acts: List[np.ndarray]       # post-requant uint8 activations for hidden layers (B, N_out)
    preds: np.ndarray            # int64 predicted classes (B,)
    activity: int                # total MACs per sample


def ann_forward_golden(
    x_uint8: np.ndarray,
    weights_q: Sequence[np.ndarray],
    requant_m: Sequence[int],
    requant_s: Sequence[int],
    activation_bits: int = 8,
) -> ANNGoldenTrace:
    """Run bit-exact integer-only ANN inference on a single sample or batch."""
    arr = np.asarray(x_uint8, dtype=np.int64)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]

    qmax_a = (1 << activation_bits) - 1
    num_layers = len(weights_q)
    if len(requant_m) != num_layers - 1 or len(requant_s) != num_layers - 1:
        raise ValueError("requant_m and requant_s must have length num_layers - 1")

    accs: List[np.ndarray] = []
    acts: List[np.ndarray] = []
    macs_per_sample = 0

    curr = arr
    for idx, w_q in enumerate(weights_q):
        w_int = np.asarray(w_q, dtype=np.int64)
        n_out, n_in = w_int.shape
        macs_per_sample += n_out * n_in

        acc = curr @ w_int.T  # exact int64 MAC
        accs.append(acc[0] if single else acc)

        if idx < num_layers - 1:
            m = int(requant_m[idx])
            s = int(requant_s[idx])
            scaled = (acc * m) >> s  # arithmetic right shift (floor), matches Chisel SInt >> s
            curr = np.clip(scaled, 0, qmax_a)
            acts.append((curr[0] if single else curr).astype(np.uint8))

    preds = np.argmax(accs[-1], axis=-1).astype(np.int64)
    return ANNGoldenTrace(
        accs=accs,
        acts=acts,
        preds=preds,
        activity=macs_per_sample,
    )

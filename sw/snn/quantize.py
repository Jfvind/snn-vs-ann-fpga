"""Symmetric int8 weight and threshold quantization for the SNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from snn.model import SNN


@dataclass
class QuantizedSNN:
    weights_q: List[np.ndarray]   # int64 arrays (N_out, N_in) in [-127, 127]
    weight_scales: List[float]
    thresholds: List[int]         # integer firing thresholds per layer
    leak_shift: int
    reset_mechanism: str


def quantize_snn(
    model: SNN,
    weight_bits: int = 8,
    leak_shift: int = 3,
) -> QuantizedSNN:
    """Quantize a trained bias-free SNN to int8 weights and integer thresholds."""
    qmax_w = (1 << (weight_bits - 1)) - 1  # 127 for 8-bit
    weights_q: List[np.ndarray] = []
    weight_scales: List[float] = []
    thresholds: List[int] = []

    for linear in model.linears:
        w_np = linear.weight.detach().cpu().numpy()
        w_abs_max = float(np.max(np.abs(w_np)))
        s_w = (w_abs_max / qmax_w) if w_abs_max > 0.0 else 1.0
        w_q = np.clip(np.round(w_np / s_w), -qmax_w, qmax_w).astype(np.int64)
        thr = max(1, int(round(model.threshold / s_w)))

        weights_q.append(w_q)
        weight_scales.append(s_w)
        thresholds.append(thr)

    return QuantizedSNN(
        weights_q=weights_q,
        weight_scales=weight_scales,
        thresholds=thresholds,
        leak_shift=leak_shift,
        reset_mechanism=model.reset_mechanism,
    )

"""Post-training symmetric int8 weight + uint8 activation quantization for the ANN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

from ann.model import MLP


@dataclass
class QuantizedANN:
    weights_q: List[np.ndarray]    # int64 arrays of shape (N_out, N_in), values in [-127, 127]
    weight_scales: List[float]
    requant_m: List[int]           # length = num_layers - 1 (last layer skips requant)
    requant_s: List[int]           # length = num_layers - 1


def quantize_multiplier(real_scale: float, m_bits: int = 16) -> Tuple[int, int]:
    """Approximate `real_scale` as M / 2^S with signed-positive M < 2^(m_bits - 1)."""
    if real_scale <= 0.0:
        return 0, 0
    m_max = (1 << (m_bits - 1)) - 1  # fits in signed m_bits-wide SInt
    # Choose largest S such that round(real_scale * 2^S) <= m_max
    s = 0
    while s < 30 and round(real_scale * (1 << (s + 1))) <= m_max:
        s += 1
    m = int(round(real_scale * (1 << s)))
    if m > m_max:
        m = m_max
    if m == 0:
        # real_scale very small; allow larger S up to 31
        while s < 31 and round(real_scale * (1 << s)) == 0:
            s += 1
        m = min(m_max, int(round(real_scale * (1 << s))))
    return m, s


@torch.no_grad()
def quantize_ann(
    model: MLP,
    calib_x_uint8: np.ndarray,
    weight_bits: int = 8,
    activation_bits: int = 8,
    requant_m_bits: int = 16,
) -> QuantizedANN:
    """Quantize a trained bias-free MLP to int8 weights and uint8 activations."""
    model.eval()
    qmax_w = (1 << (weight_bits - 1)) - 1  # 127 for 8-bit
    qmax_a = (1 << activation_bits) - 1    # 255 for 8-bit

    weights_q: List[np.ndarray] = []
    weight_scales: List[float] = []
    requant_m: List[int] = []
    requant_s: List[int] = []

    s_x = 1.0 / float(qmax_a)
    x_f = torch.from_numpy(calib_x_uint8.astype(np.float32) * s_x)

    num_layers = len(model.linears)
    for idx, linear in enumerate(model.linears):
        w_np = linear.weight.detach().cpu().numpy()
        w_abs_max = float(np.max(np.abs(w_np)))
        s_w = (w_abs_max / qmax_w) if w_abs_max > 0.0 else 1.0
        w_q = np.clip(np.round(w_np / s_w), -qmax_w, qmax_w).astype(np.int64)

        weights_q.append(w_q)
        weight_scales.append(s_w)

        w_deq = torch.from_numpy((w_q.astype(np.float32) * s_w).T)
        pre_act = x_f @ w_deq

        if idx < num_layers - 1:
            act = torch.relu(pre_act)
            a_max = float(torch.max(act).item())
            s_out = (a_max / qmax_a) if a_max > 0.0 else (1.0 / qmax_a)
            real_scale = (s_x * s_w) / s_out
            m, s = quantize_multiplier(real_scale, m_bits=requant_m_bits)
            requant_m.append(m)
            requant_s.append(s)
            # Propagate quantized-equivalent activations to next layer for accurate calibration
            x_f = torch.clamp(torch.round(act / s_out), 0, qmax_a) * s_out
            s_x = s_out

    return QuantizedANN(
        weights_q=weights_q,
        weight_scales=weight_scales,
        requant_m=requant_m,
        requant_s=requant_s,
    )

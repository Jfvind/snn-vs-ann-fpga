"""Bit-exact integer-only golden model for the SNN core.

Matches docs/spec.md and docs/assumptions.md:
Per layer, per time step:
  1. Leak:      V -= V >> leak_shift  (arithmetic right shift, floor)
  2. Integrate: V += W @ spk_in[t]
  3. Compare:   spk_out[t] = (V >= threshold)
  4. Reset:     V = V - threshold (subtract) or 0 (zero) where spk_out[t] == 1
Classification: argmax over output spike counts across all time steps (ties -> lowest index).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class SNNGoldenTrace:
    membranes: List[np.ndarray]   # per-layer post-reset V: (T, N_out) or (B, T, N_out)
    spikes: List[np.ndarray]      # per-layer spikes {0, 1}: (T, N_out) or (B, T, N_out)
    spike_counts: np.ndarray      # output spike counts: (N_out,) or (B, N_out)
    preds: np.ndarray             # int64 predicted classes (scalar or (B,))
    activity: np.ndarray          # synaptic events per sample (scalar or (B,))


def snn_forward_golden(
    spikes_in: np.ndarray,
    weights_q: Sequence[np.ndarray],
    thresholds: Sequence[int],
    leak_shift: int = 3,
    reset_mechanism: str = "subtract",
) -> SNNGoldenTrace:
    """Run bit-exact integer-only SNN inference on (T, N_in) or (B, T, N_in) spikes."""
    if reset_mechanism not in ("subtract", "zero"):
        raise ValueError(f"Unsupported reset_mechanism: {reset_mechanism!r}")

    arr = np.asarray(spikes_in, dtype=np.int64)
    single = arr.ndim == 2
    if single:
        arr = arr[np.newaxis, :, :]  # (1, T, N_in)
    if arr.ndim != 3:
        raise ValueError(f"Expected (T, N_in) or (B, T, N_in), got {arr.shape}")

    batch_size, timesteps, _ = arr.shape
    num_layers = len(weights_q)
    if len(thresholds) != num_layers:
        raise ValueError("thresholds length must match weights_q length")

    membranes: List[np.ndarray] = []
    spikes_all: List[np.ndarray] = []
    activity = np.zeros(batch_size, dtype=np.int64)

    curr_spikes = arr  # (B, T, N_in)
    for w_q, thr in zip(weights_q, thresholds):
        w_int = np.asarray(w_q, dtype=np.int64)
        n_out, _ = w_int.shape
        thr_int = int(thr)

        v = np.zeros((batch_size, n_out), dtype=np.int64)
        layer_mems = np.zeros((batch_size, timesteps, n_out), dtype=np.int64)
        layer_spks = np.zeros((batch_size, timesteps, n_out), dtype=np.uint8)

        for t in range(timesteps):
            spk_t = curr_spikes[:, t, :]  # (B, N_in)
            activity += np.sum(spk_t, axis=1) * n_out

            # 1. Leak (arithmetic right shift)
            v = v - (v >> leak_shift)
            # 2. Integrate
            v = v + (spk_t @ w_int.T)
            # 3. Compare & fire
            fired = v >= thr_int
            # 4. Reset
            if reset_mechanism == "subtract":
                v = np.where(fired, v - thr_int, v)
            else:
                v = np.where(fired, 0, v)

            layer_mems[:, t, :] = v
            layer_spks[:, t, :] = fired.astype(np.uint8)

        membranes.append(layer_mems[0] if single else layer_mems)
        spikes_all.append(layer_spks[0] if single else layer_spks)
        curr_spikes = layer_spks.astype(np.int64)

    out_spks = spikes_all[-1]
    spike_counts = np.sum(out_spks, axis=-2, dtype=np.int64)
    preds = np.argmax(spike_counts, axis=-1).astype(np.int64)

    return SNNGoldenTrace(
        membranes=membranes,
        spikes=spikes_all,
        spike_counts=spike_counts,
        preds=preds,
        activity=activity[0] if single else activity,
    )

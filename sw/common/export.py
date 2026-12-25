"""Export quantized weights to two's-complement .hex memory init files.

Matches docs/spec.md ("Weight files"):
- File naming: weights/<net>_l<layer>_b<bank>.hex (1-based layer, 0-based bank).
- Format: one two's-complement hex value per line (e.g. -3 -> fd for 8-bit weights).
- Banking: with P = num_pe banks, output neuron o goes in bank (o % P) at
  address (o // P) * N_in + i. For P = 1, this is row-major [o][i].
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np


def _to_twos_complement_hex(val: int, bits: int) -> str:
    mask = (1 << bits) - 1
    hex_digits = (bits + 3) // 4
    return f"{val & mask:0{hex_digits}x}"


def _from_twos_complement_hex(token: str, bits: int) -> int:
    raw = int(token, 16)
    sign_bit = 1 << (bits - 1)
    if raw & sign_bit:
        return raw - (1 << bits)
    return raw


def weight_hex_path(out_dir: Path, net: str, layer_idx_1based: int, bank: int) -> Path:
    return Path(out_dir) / f"{net}_l{layer_idx_1based}_b{bank}.hex"


def export_layer_weights(
    weights: np.ndarray,
    out_dir: Path,
    net: str,
    layer_idx_1based: int,
    num_pe: int = 1,
    weight_bits: int = 8,
) -> List[Path]:
    """Write a single layer's (N_out, N_in) int weights to banked .hex files."""
    w = np.asarray(weights, dtype=np.int64)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D (N_out, N_in) weights, got {w.shape}")
    if num_pe < 1:
        raise ValueError(f"num_pe must be >= 1, got {num_pe}")

    min_val = -(1 << (weight_bits - 1))
    max_val = (1 << (weight_bits - 1)) - 1
    if np.any(w < min_val) or np.any(w > max_val):
        raise ValueError(f"Weights out of {weight_bits}-bit signed range [{min_val}, {max_val}]")

    n_out, n_in = w.shape
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    for bank in range(num_pe):
        bank_neurons = w[bank::num_pe, :]  # rows o where o % num_pe == bank, in order of o // num_pe
        lines = [
            _to_twos_complement_hex(int(val), weight_bits)
            for val in bank_neurons.reshape(-1)
        ]
        fpath = weight_hex_path(out_path, net, layer_idx_1based, bank)
        fpath.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(fpath)
    return written


def export_network_weights(
    layers_weights: Sequence[np.ndarray],
    out_dir: Path,
    net: str,
    num_pe: int = 1,
    weight_bits: int = 8,
) -> List[Path]:
    """Export all layers of a network (`net` in 'ann' | 'snn')."""
    written: List[Path] = []
    for idx, w in enumerate(layers_weights, start=1):
        written.extend(
            export_layer_weights(
                w,
                out_dir=out_dir,
                net=net,
                layer_idx_1based=idx,
                num_pe=num_pe,
                weight_bits=weight_bits,
            )
        )
    return written


def read_layer_weights(
    out_dir: Path,
    net: str,
    layer_idx_1based: int,
    n_out: int,
    n_in: int,
    num_pe: int = 1,
    weight_bits: int = 8,
) -> np.ndarray:
    """Read banked .hex weight files back into a (n_out, n_in) int64 array."""
    out = np.zeros((n_out, n_in), dtype=np.int64)
    for bank in range(num_pe):
        fpath = weight_hex_path(out_dir, net, layer_idx_1based, bank)
        tokens = [line.strip() for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        vals = np.array([_from_twos_complement_hex(tok, weight_bits) for tok in tokens], dtype=np.int64)
        expected_neurons = len(range(bank, n_out, num_pe))
        if vals.size != expected_neurons * n_in:
            raise ValueError(
                f"{fpath}: expected {expected_neurons * n_in} entries, got {vals.size}"
            )
        out[bank::num_pe, :] = vals.reshape(expected_neurons, n_in)
    return out

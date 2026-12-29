"""Deterministic LFSR rate encoding and AER event packing.

Matches docs/spec.md and docs/assumptions.md:
- 16-bit right-shift Fibonacci LFSR, polynomial x^16 + x^14 + x^13 + x^11 + 1.
- Seed 0xACE1 (snn.lfsr_seed), reset at the start of every image.
- Spike when pixel_uint8 > (lfsr & 0xFF), advancing once per pixel per step.
- Packed u16 event: [15:10] timestep, [9:0] input address.
"""

from __future__ import annotations

import numpy as np

DEFAULT_LFSR_SEED = 0xACE1


def lfsr16_step(state: int) -> int:
    """Advance 16-bit right-shift Fibonacci LFSR (taps 16, 14, 13, 11) by one step."""
    state &= 0xFFFF
    if state == 0:
        raise ValueError("LFSR state must be non-zero")
    fb = ((state >> 0) ^ (state >> 2) ^ (state >> 3) ^ (state >> 5)) & 1
    return (state >> 1) | (fb << 15)


def lfsr16_sequence(n: int, seed: int = DEFAULT_LFSR_SEED) -> np.ndarray:
    """Return `n` 8-bit threshold bytes (lfsr & 0xFF), starting from `seed`."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    state = seed & 0xFFFF
    if state == 0:
        raise ValueError("LFSR seed must be non-zero")
    out = np.empty(n, dtype=np.uint8)
    for idx in range(n):
        out[idx] = state & 0xFF
        state = lfsr16_step(state)
    return out


def rate_encode_lfsr(
    pixels: np.ndarray,
    timesteps: int,
    seed: int = DEFAULT_LFSR_SEED,
) -> np.ndarray:
    """Encode uint8 pixel array into binary spikes using the 16-bit LFSR.

    Args:
        pixels: uint8 array of shape (N_in,) or (B, N_in).
        timesteps: number of SNN time steps.
        seed: 16-bit non-zero LFSR seed (reset per image).

    Returns:
        uint8 {0, 1} array of shape (timesteps, N_in) or (B, timesteps, N_in).
    """
    arr = np.asarray(pixels, dtype=np.uint8)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D pixel array, got shape {arr.shape}")

    n_in = arr.shape[1]
    thresholds = lfsr16_sequence(timesteps * n_in, seed=seed).reshape(timesteps, n_in)
    # Broadcast (B, 1, N_in) > (1, T, N_in) -> (B, T, N_in)
    spikes = (arr[:, np.newaxis, :] > thresholds[np.newaxis, :, :]).astype(np.uint8)
    return spikes[0] if single else spikes


def latency_encode(
    pixels: np.ndarray,
    timesteps: int,
    threshold: int = 0,
) -> np.ndarray:
    """Encode uint8 pixel array into single-spike latency-coded trains.

    Pixels > `threshold` emit exactly one spike at t = ((255 - p) * (timesteps - 1)) // 254
    (brighter pixels spike earlier: 255 -> t=0, 1 -> t=timesteps-1).
    Pixels <= `threshold` never spike.

    Args:
        pixels: uint8 array of shape (N_in,) or (B, N_in).
        timesteps: number of SNN time steps (must be >= 1).
        threshold: minimum pixel value required to emit a spike (default 0).

    Returns:
        uint8 {0, 1} array of shape (timesteps, N_in) or (B, timesteps, N_in).
    """
    if timesteps <= 0:
        raise ValueError(f"timesteps must be positive, got {timesteps}")
    arr = np.asarray(pixels, dtype=np.uint8)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D pixel array, got shape {arr.shape}")

    batch_size, n_in = arr.shape
    spikes = np.zeros((batch_size, timesteps, n_in), dtype=np.uint8)
    active = arr > threshold
    if np.any(active):
        t_idx = ((255 - arr.astype(np.int64)) * (timesteps - 1)) // 254
        b_idx, p_idx = np.nonzero(active)
        spikes[b_idx, t_idx[b_idx, p_idx], p_idx] = 1
    return spikes[0] if single else spikes


def spikes_to_events(spikes: np.ndarray) -> np.ndarray:
    """Pack (timesteps, N_in) binary spikes into sorted u16 AER events.

    Event format: [15:10] timestep (0..63), [9:0] input address (0..1023).
    """
    spk = np.asarray(spikes)
    if spk.ndim != 2:
        raise ValueError(f"Expected 2D (T, N_in) spike array, got shape {spk.shape}")
    timesteps, n_in = spk.shape
    if timesteps > 64:
        raise ValueError(f"timesteps={timesteps} exceeds 6-bit event field (max 64)")
    if n_in > 1024:
        raise ValueError(f"n_in={n_in} exceeds 10-bit event address field (max 1024)")

    t_idx, addr_idx = np.nonzero(spk)
    return ((t_idx.astype(np.uint16) << 10) | addr_idx.astype(np.uint16))


def events_to_spikes(events: np.ndarray, timesteps: int, n_in: int) -> np.ndarray:
    """Unpack u16 AER events into a (timesteps, n_in) uint8 {0, 1} spike array."""
    ev = np.asarray(events, dtype=np.uint16)
    spikes = np.zeros((timesteps, n_in), dtype=np.uint8)
    if ev.size == 0:
        return spikes
    t_idx = (ev >> 10) & 0x3F
    addr_idx = ev & 0x3FF
    if np.any(t_idx >= timesteps) or np.any(addr_idx >= n_in):
        raise ValueError("Event timestep or address out of bounds")
    spikes[t_idx, addr_idx] = 1
    return spikes

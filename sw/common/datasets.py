from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import tonic
from torchvision import datasets

from common.paths import data_dir

NMNIST_SENSOR_SIZE = 34
NMNIST_CROP_SIZE = 28
NMNIST_CROP_OFFSET = (NMNIST_SENSOR_SIZE - NMNIST_CROP_SIZE) // 2  # 3


def downsample_uint8(img: np.ndarray, target_size: int) -> np.ndarray:
    """Resize a 2D uint8 image to (target_size, target_size) using bilinear resampling."""
    if img.shape == (target_size, target_size):
        return img.astype(np.uint8, copy=False)
    pil_img = Image.fromarray(img.astype(np.uint8, copy=False), mode="L")
    resized = pil_img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def load_mnist(
    train: bool,
    root: Path | None = None,
    input_size: int = 28,
    download: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load MNIST as (images_uint8[N, input_size^2], labels_int64[N])."""


    root_path = Path(root) if root is not None else data_dir()
    ds = datasets.MNIST(root=root_path, train=train, download=download)
    imgs = ds.data.numpy().astype(np.uint8)  # (N, 28, 28)
    labels = ds.targets.numpy().astype(np.int64)

    if input_size != 28:
        imgs = np.stack([downsample_uint8(im, input_size) for im in imgs], axis=0)

    return imgs.reshape(len(imgs), -1), labels


def bin_nmnist_events(
    events: np.ndarray,
    timesteps: int,
    input_size: int = 28,
) -> np.ndarray:
    """Center-crop N-MNIST events to 28x28, merge polarities, and bin into `timesteps`.

    Args:
        events: structured numpy array with fields ('x', 'y', 'p', 't') or ('t', 'x', 'y', 'p').
        timesteps: number of discrete SNN time bins.
        input_size: 28 (native crop) or 16 (downsampled fallback).

    Returns:
        uint8 {0, 1} array of shape (timesteps, input_size * input_size).
    """
    if timesteps <= 0:
        raise ValueError(f"timesteps must be positive, got {timesteps}")
    spikes = np.zeros((timesteps, input_size * input_size), dtype=np.uint8)
    if len(events) == 0:
        return spikes

    xs = np.asarray(events["x"], dtype=np.int64) - NMNIST_CROP_OFFSET
    ys = np.asarray(events["y"], dtype=np.int64) - NMNIST_CROP_OFFSET
    ts = np.asarray(events["t"], dtype=np.int64)

    mask = (xs >= 0) & (xs < NMNIST_CROP_SIZE) & (ys >= 0) & (ys < NMNIST_CROP_SIZE)
    if not np.any(mask):
        return spikes

    xs = xs[mask]
    ys = ys[mask]
    ts = ts[mask]

    if input_size != NMNIST_CROP_SIZE:
        xs = (xs * input_size) // NMNIST_CROP_SIZE
        ys = (ys * input_size) // NMNIST_CROP_SIZE

    t_min = int(ts.min())
    t_max = int(ts.max())
    if t_max > t_min:
        t_bins = ((ts - t_min) * timesteps) // (t_max - t_min + 1)
        t_bins = np.clip(t_bins, 0, timesteps - 1)
    else:
        t_bins = np.zeros_like(ts)

    addrs = ys * input_size + xs
    spikes[t_bins, addrs] = 1
    return spikes


def load_nmnist(
    train: bool,
    timesteps: int,
    root: Path | None = None,
    input_size: int = 28,
    limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load N-MNIST as binned binary spikes (N, timesteps, input_size^2) and int64 labels."""
    root_path = Path(root) if root is not None else data_dir()
    ds = tonic.datasets.NMNIST(save_to=str(root_path), train=train)
    n = len(ds) if limit is None else min(limit, len(ds))
    xs = np.empty((n, timesteps, input_size * input_size), dtype=np.uint8)
    ys = np.empty(n, dtype=np.int64)
    for idx in range(n):
        events, label = ds[idx]
        xs[idx] = bin_nmnist_events(events, timesteps=timesteps, input_size=input_size)
        ys[idx] = int(label)
    return xs, ys

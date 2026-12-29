"""Tests for LFSR rate encoding, AER event packing, and dataset preprocessing."""

import numpy as np
import pytest
import tonic

from common import datasets, encoding, paths


def test_lfsr16_maximal_period_prefix_and_nonzero():
    seq = encoding.lfsr16_sequence(256, seed=0xACE1)
    assert seq.dtype == np.uint8
    assert seq.shape == (256,)
    assert seq[0] == (0xACE1 & 0xFF)
    assert len(np.unique(seq)) > 100


def test_lfsr16_zero_seed_rejected():
    with pytest.raises(ValueError):
        encoding.lfsr16_sequence(10, seed=0)


def test_rate_encode_lfsr_bounds_and_determinism():
    pixels = np.array([0, 128, 255], dtype=np.uint8)
    s1 = encoding.rate_encode_lfsr(pixels, timesteps=25, seed=0xACE1)
    s2 = encoding.rate_encode_lfsr(pixels, timesteps=25, seed=0xACE1)
    assert s1.shape == (25, 3)
    assert np.array_equal(s1, s2)
    assert np.all(s1[:, 0] == 0)  # pixel 0 is never > lfsr[7:0]
    assert s1[:, 2].sum() >= 24  # pixel 255 spikes whenever lfsr[7:0] < 255


def test_rate_encode_lfsr_batch_matches_single():
    rng = np.random.default_rng(0)
    batch = rng.integers(0, 256, size=(4, 16), dtype=np.uint8)
    spk_batch = encoding.rate_encode_lfsr(batch, timesteps=10)
    assert spk_batch.shape == (4, 10, 16)
    for i in range(4):
        assert np.array_equal(spk_batch[i], encoding.rate_encode_lfsr(batch[i], timesteps=10))


def test_spikes_events_round_trip():
    spikes = np.zeros((10, 16), dtype=np.uint8)
    spikes[0, 3] = 1
    spikes[4, 15] = 1
    spikes[9, 0] = 1

    ev = encoding.spikes_to_events(spikes)
    assert ev.dtype == np.uint16
    assert list(ev) == [(0 << 10) | 3, (4 << 10) | 15, (9 << 10) | 0]

    unpacked = encoding.events_to_spikes(ev, timesteps=10, n_in=16)
    assert np.array_equal(unpacked, spikes)


def test_bin_nmnist_events_crop_merge_and_binary_or():
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("p", np.int8), ("t", np.int64)])
    events = np.array(
        [
            (0, 0, 1, 0),       # outside 28x28 crop -> ignored
            (33, 33, 0, 50),    # outside 28x28 crop -> ignored
            (3, 3, 1, 0),       # crop (0, 0) -> addr 0, bin 0
            (3, 3, 0, 1),       # same pixel, opposite polarity -> binary OR = 1
            (30, 30, 1, 99),    # crop (27, 27) -> addr 783, bin 4
        ],
        dtype=dtype,
    )
    binned = datasets.bin_nmnist_events(events, timesteps=5, input_size=28)
    assert binned.shape == (5, 784)
    assert binned.dtype == np.uint8
    assert binned[0, 0] == 1
    assert binned[4, 783] == 1
    assert binned.sum() == 2


def test_bin_nmnist_events_downsample_16x16():
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("p", np.int8), ("t", np.int64)])
    events = np.array([(3, 3, 1, 0), (30, 30, 1, 100)], dtype=dtype)
    binned = datasets.bin_nmnist_events(events, timesteps=4, input_size=16)
    assert binned.shape == (4, 256)
    assert binned[0, 0] == 1
    assert binned[3, 255] == 1


def test_latency_encode_single_and_batch():
    pixels = np.array([0, 1, 128, 255], dtype=np.uint8)
    spk = encoding.latency_encode(pixels, timesteps=10)
    assert spk.shape == (10, 4)
    assert spk.dtype == np.uint8
    assert spk[:, 0].sum() == 0   # pixel 0 never spikes
    assert spk[0, 3] == 1         # pixel 255 spikes earliest (t=0)
    assert spk[9, 1] == 1         # pixel 1 spikes latest (t=9)
    assert spk[:, 1].sum() == 1   # at most 1 spike per pixel
    assert spk[:, 2].sum() == 1
    assert spk[:, 3].sum() == 1

    batch = np.stack([pixels, pixels], axis=0)
    spk_b = encoding.latency_encode(batch, timesteps=10)
    assert spk_b.shape == (2, 10, 4)
    assert np.array_equal(spk_b[0], spk)
    assert np.array_equal(spk_b[1], spk)


def test_load_nmnist_uses_tonic_and_bins(monkeypatch, tmp_path):
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("p", np.int8), ("t", np.int64)])
    fake_events = np.array([(3, 3, 1, 0), (30, 30, 0, 100)], dtype=dtype)

    class FakeNMNIST:
        def __init__(self, save_to, train):
            self.save_to = save_to
            self.train = train

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            return fake_events, idx + 1

    monkeypatch.setattr(tonic.datasets, "NMNIST", FakeNMNIST)
    xs, ys = datasets.load_nmnist(train=False, timesteps=5, root=tmp_path, input_size=28, limit=2)
    assert xs.shape == (2, 5, 784)
    assert xs.dtype == np.uint8
    assert list(ys) == [1, 2]
    assert xs[0, 0, 0] == 1
    assert xs[0, 4, 783] == 1


@pytest.mark.data
def test_load_mnist_shapes_if_present():
    if not (paths.data_dir() / "MNIST").exists():
        pytest.skip("MNIST not downloaded")
    imgs, labels = datasets.load_mnist(train=False, input_size=28)
    assert imgs.shape == (10_000, 784)
    assert imgs.dtype == np.uint8
    assert labels.shape == (10_000,)

    imgs16, _ = datasets.load_mnist(train=False, input_size=16)
    assert imgs16.shape == (10_000, 256)
    assert imgs16.dtype == np.uint8

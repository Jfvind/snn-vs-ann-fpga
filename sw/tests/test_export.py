"""Tests for config loading and weight .hex export/round-trip."""

import numpy as np
import pytest

from common import config, export


def test_load_default_config():
    cfg = config.load_config()
    assert cfg["common"]["layers"] == [784, 128, 10]
    assert cfg["common"]["weight_bits"] == 8
    assert cfg["snn"]["timesteps"] == 25


def test_export_spec_example_hex_values(tmp_path):
    w = np.array([[-3, 0, 127, -127]], dtype=np.int64)
    paths = export.export_layer_weights(w, tmp_path, net="ann", layer_idx_1based=1, num_pe=1, weight_bits=8)
    assert len(paths) == 1
    assert paths[0].name == "ann_l1_b0.hex"
    lines = paths[0].read_text(encoding="utf-8").strip().splitlines()
    assert lines == ["fd", "00", "7f", "81"]


@pytest.mark.parametrize("num_pe", [1, 2, 4])
def test_export_round_trip_banked(tmp_path, num_pe):
    rng = np.random.default_rng(42)
    w1 = rng.integers(-127, 128, size=(10, 16), dtype=np.int64)
    w2 = rng.integers(-127, 128, size=(5, 10), dtype=np.int64)

    export.export_network_weights([w1, w2], tmp_path, net="snn", num_pe=num_pe, weight_bits=8)

    r1 = export.read_layer_weights(tmp_path, net="snn", layer_idx_1based=1, n_out=10, n_in=16, num_pe=num_pe)
    r2 = export.read_layer_weights(tmp_path, net="snn", layer_idx_1based=2, n_out=5, n_in=10, num_pe=num_pe)
    assert np.array_equal(r1, w1)
    assert np.array_equal(r2, w2)


def test_export_out_of_range_raises(tmp_path):
    w = np.array([[128, 0]], dtype=np.int64)
    with pytest.raises(ValueError):
        export.export_layer_weights(w, tmp_path, net="ann", layer_idx_1based=1, weight_bits=8)

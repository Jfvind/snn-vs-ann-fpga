"""Tests for RTL test vector generation (#11)."""

import json

from scripts import gen_vectors


def test_generate_tiny_vectors_schema_and_consistency(tmp_path):
    ann_p, snn_p = gen_vectors.generate_tiny_vectors(tmp_path, num_samples=3, seed=42)
    ann = json.loads(ann_p.read_text(encoding="utf-8"))
    snn = json.loads(snn_p.read_text(encoding="utf-8"))

    assert ann["layers"] == [16, 8, 4]
    assert len(ann["samples"]) == 3
    for s in ann["samples"]:
        assert len(s["input_uint8"]) == 16
        assert len(s["accs"]) == 2
        assert len(s["acts"]) == 1
        assert 0 <= s["pred"] < 4
        assert s["activity"] == 16 * 8 + 8 * 4

    assert snn["layers"] == [16, 8, 4]
    assert snn["timesteps"] == 4
    assert snn["lfsr_seed"] == 0xACE1
    assert len(snn["samples"]) == 3
    for s in snn["samples"]:
        assert len(s["input_uint8"]) == 16
        assert len(s["membranes"]) == 2
        assert len(s["spikes"]) == 2
        assert len(s["spike_counts"]) == 4
        assert 0 <= s["pred"] < 4

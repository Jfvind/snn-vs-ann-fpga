"""Generate JSON test vectors for ChiselTest RTL verification (#11).

Usage (from sw/):
    python -m scripts.gen_vectors --tiny                 # small 16-8-4 CI vectors -> hw/src/test/resources/vectors/
    python -m scripts.gen_vectors --mnist --num 20       # full 784-128-10 vectors -> sw/data/vectors/ (git-ignored)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from ann.golden import ann_forward_golden
from common import config as cfg_mod
from common import datasets, encoding, export, paths
from snn.golden import snn_forward_golden


def build_ann_vectors(
    inputs_uint8: np.ndarray,
    labels: Sequence[int],
    weights_q: Sequence[np.ndarray],
    requant_m: Sequence[int],
    requant_s: Sequence[int],
    layers: Sequence[int],
) -> Dict[str, Any]:
    """Run ANN golden model on `inputs_uint8` and serialize traces."""
    samples: List[Dict[str, Any]] = []
    for x, lbl in zip(inputs_uint8, labels):
        tr = ann_forward_golden(x, weights_q, requant_m, requant_s)
        samples.append(
            {
                "label": int(lbl),
                "input_uint8": [int(v) for v in x],
                "accs": [[int(v) for v in layer_acc] for layer_acc in tr.accs],
                "acts": [[int(v) for v in layer_act] for layer_act in tr.acts],
                "pred": int(tr.preds),
                "activity": int(tr.activity),
            }
        )
    return {
        "layers": [int(x) for x in layers],
        "requant_m": [int(m) for m in requant_m],
        "requant_s": [int(s) for s in requant_s],
        "weights_q": [w.tolist() for w in weights_q],
        "samples": samples,
    }


def build_snn_vectors(
    inputs_uint8: np.ndarray,
    labels: Sequence[int],
    weights_q: Sequence[np.ndarray],
    thresholds: Sequence[int],
    layers: Sequence[int],
    timesteps: int,
    leak_shift: int,
    reset_mechanism: str,
    lfsr_seed: int,
) -> Dict[str, Any]:
    """Run SNN golden model on LFSR-encoded `inputs_uint8` and serialize traces."""
    samples: List[Dict[str, Any]] = []
    for x, lbl in zip(inputs_uint8, labels):
        spk_in = encoding.rate_encode_lfsr(x, timesteps=timesteps, seed=lfsr_seed)
        events = encoding.spikes_to_events(spk_in)
        tr = snn_forward_golden(
            spk_in,
            weights_q,
            thresholds,
            leak_shift=leak_shift,
            reset_mechanism=reset_mechanism,
        )
        samples.append(
            {
                "label": int(lbl),
                "input_uint8": [int(v) for v in x],
                "events_u16": [int(e) for e in events],
                "membranes": [m.tolist() for m in tr.membranes],
                "spikes": [s.tolist() for s in tr.spikes],
                "spike_counts": [int(c) for c in tr.spike_counts],
                "pred": int(tr.preds),
                "activity": int(tr.activity),
            }
        )
    return {
        "layers": [int(x) for x in layers],
        "timesteps": int(timesteps),
        "leak_shift": int(leak_shift),
        "reset": reset_mechanism,
        "lfsr_seed": int(lfsr_seed),
        "thresholds": [int(t) for t in thresholds],
        "weights_q": [w.tolist() for w in weights_q],
        "samples": samples,
    }


def generate_tiny_vectors(out_dir: Path, num_samples: int = 4, seed: int = 0) -> Tuple[Path, Path]:
    """Generate small deterministic 16-8-4 (T=4) vectors for CI."""
    rng = np.random.default_rng(seed)
    layers = [16, 8, 4]
    w_ann = [
        rng.integers(-32, 33, size=(8, 16), dtype=np.int64),
        rng.integers(-32, 33, size=(4, 8), dtype=np.int64),
    ]
    w_snn = [
        rng.integers(-32, 33, size=(8, 16), dtype=np.int64),
        rng.integers(-32, 33, size=(4, 8), dtype=np.int64),
    ]
    x = rng.integers(0, 256, size=(num_samples, 16), dtype=np.uint8)
    labels = list(range(num_samples))

    ann_doc = build_ann_vectors(x, labels, w_ann, requant_m=[3], requant_s=[6], layers=layers)
    snn_doc = build_snn_vectors(
        x,
        labels,
        w_snn,
        thresholds=[40, 25],
        layers=layers,
        timesteps=4,
        leak_shift=3,
        reset_mechanism="subtract",
        lfsr_seed=0xACE1,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ann_path = out_dir / "ann_tiny.json"
    snn_path = out_dir / "snn_tiny.json"
    ann_path.write_text(json.dumps(ann_doc, indent=2) + "\n", encoding="utf-8")
    snn_path.write_text(json.dumps(snn_doc, indent=2) + "\n", encoding="utf-8")
    return ann_path, snn_path


def generate_mnist_vectors(
    out_dir: Path,
    weights_dir: Path,
    num_samples: int = 20,
) -> List[Path]:
    """Generate full-size MNIST vectors using exported weights and config/network.json."""
    cfg = cfg_mod.load_config()
    common = cfg["common"]
    snn_cfg = cfg["snn"]
    exp_cfg = cfg["export"]
    layers = common["layers"]
    num_pe = common["num_pe"]
    w_bits = common["weight_bits"]

    x_test, y_test = datasets.load_mnist(train=False, input_size=common["input_size"])
    x_sub, y_sub = x_test[:num_samples], y_test[:num_samples]

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    if exp_cfg["ann"]["requant_m"]:
        w_ann = [
            export.read_layer_weights(weights_dir, "ann", l + 1, layers[l + 1], layers[l], num_pe, w_bits)
            for l in range(len(layers) - 1)
        ]
        ann_doc = build_ann_vectors(
            x_sub,
            y_sub,
            w_ann,
            requant_m=exp_cfg["ann"]["requant_m"],
            requant_s=exp_cfg["ann"]["requant_s"],
            layers=layers,
        )
        p = out_dir / "ann_mnist.json"
        p.write_text(json.dumps(ann_doc) + "\n", encoding="utf-8")
        written.append(p)

    if exp_cfg["snn"]["threshold"]:
        w_snn = [
            export.read_layer_weights(weights_dir, "snn", l + 1, layers[l + 1], layers[l], num_pe, w_bits)
            for l in range(len(layers) - 1)
        ]
        snn_doc = build_snn_vectors(
            x_sub,
            y_sub,
            w_snn,
            thresholds=exp_cfg["snn"]["threshold"],
            layers=layers,
            timesteps=snn_cfg["timesteps"],
            leak_shift=snn_cfg["leak_shift"],
            reset_mechanism=snn_cfg["reset"],
            lfsr_seed=snn_cfg["lfsr_seed"],
        )
        p = out_dir / "snn_mnist.json"
        p.write_text(json.dumps(snn_doc) + "\n", encoding="utf-8")
        written.append(p)

    return written


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate RTL test vectors.")
    p.add_argument("--tiny", action="store_true", help="Generate tiny CI vectors into hw/src/test/resources/vectors")
    p.add_argument("--mnist", action="store_true", help="Generate MNIST vectors into sw/data/vectors")
    p.add_argument("--num", type=int, default=20, help="Number of MNIST samples")
    p.add_argument("--weights-dir", type=Path, default=paths.REPO_ROOT / "weights")
    args = p.parse_args(argv)

    if not args.tiny and not args.mnist:
        args.tiny = True

    if args.tiny:
        tiny_dir = paths.REPO_ROOT / "hw" / "src" / "test" / "resources" / "vectors"
        ann_p, snn_p = generate_tiny_vectors(tiny_dir)
        print(f"Wrote tiny CI vectors: {ann_p}, {snn_p}")

    if args.mnist:
        vec_dir = paths.data_dir() / "vectors"
        written = generate_mnist_vectors(vec_dir, weights_dir=args.weights_dir, num_samples=args.num)
        print(f"Wrote {len(written)} MNIST vector file(s) to {vec_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

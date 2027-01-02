"""Talk to the FPGA over UART (protocol in docs/spec.md).

    python host/fpga_link.py COM5 ping
    python host/fpga_link.py COM5 classify --n 5             # random images
    python host/fpga_link.py COM5 eval --n 1000              # MNIST test set, accuracy + latency
    python host/fpga_link.py COM5 eval --n 200 --expect dummy --board pynqz2

    # Bit-exact golden-model verification against exported weights (weights/*.hex):
    python host/fpga_link.py COM5 verify --model snn --n 20
    python host/fpga_link.py COM5 verify --model snn --dataset random --n 20 --seed 0
    python host/fpga_link.py COM5 verify --model snn --dataset nmnist --n 20
    python host/fpga_link.py COM5 verify --model snn --dataset mnist-events --n 20
    python host/fpga_link.py COM5 verify --model ann --vectors sw/data/vectors/ann_mnist.json

    # Full on-board evaluation with golden verification and CSV logging:
    python host/fpga_link.py COM5 eval --n 1000 --accel snn --verify-golden
    python host/fpga_link.py COM5 eval --n 200 --dataset nmnist --accel snn --verify-golden
    python host/fpga_link.py COM5 eval --n 1000 --accel ann --verify-golden

`eval` prints accuracy and latency statistics and writes one row per sample to
results/onboard_<accel>_<board>.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import struct
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "network.json"
WEIGHTS = REPO / "weights"
RESULTS = REPO / "results"

BOARD_CLOCK_HZ = {"basys3": 100_000_000, "pynqz2": 125_000_000}

CMD_IMAGE = 0x01
CMD_EVENTS = 0x02
CMD_PING = 0x7F
STATUS_OK = 0x00
RESP_LEN = 10
SNN_MAX_EVENTS = 8192


def _ensure_sw_path() -> None:
    sw_dir = str(REPO / "sw")
    if sw_dir not in sys.path:
        sys.path.insert(0, sw_dir)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------
@dataclass
class Response:
    status: int
    cls: int
    cycles: int
    activity: int


def ping(port) -> bool:
    port.reset_input_buffer()
    port.write(bytes([CMD_PING]))
    return port.read(1) == bytes([CMD_PING])


def classify(port, image: bytes) -> Response:
    port.write(bytes([CMD_IMAGE]) + image)
    raw = port.read(RESP_LEN)
    if len(raw) != RESP_LEN:
        raise TimeoutError(f"expected {RESP_LEN} bytes, got {len(raw)}")
    return Response(*struct.unpack("<BBII", raw))


def classify_events(port, events: Sequence[int] | np.ndarray) -> Response:
    """Send an AER event stream (0x02 + u16 count + count x u16 events) and parse Response."""
    if isinstance(events, np.ndarray) and events.ndim != 1:
        raise ValueError(f"expected 1D event array, got shape {events.shape}")

    ev_list = [int(e) for e in events]
    count = len(ev_list)
    if count > 0xFFFF:
        raise ValueError(f"event count {count} exceeds u16 maximum (65535)")
    for idx, ev in enumerate(ev_list):
        if ev < 0 or ev > 0xFFFF:
            raise ValueError(f"event[{idx}]={ev} out of u16 range [0, 65535]")

    if count > SNN_MAX_EVENTS:
        warnings.warn(
            f"Event stream has {count} events, exceeding default SNN eventRam depth "
            f"({SNN_MAX_EVENTS}); hardware may truncate excess events.",
            RuntimeWarning,
            stacklevel=2,
        )

    payload = struct.pack(f"<BH{count}H", CMD_EVENTS, count, *ev_list)
    port.write(payload)
    raw = port.read(RESP_LEN)
    if len(raw) != RESP_LEN:
        raise TimeoutError(f"expected {RESP_LEN} bytes, got {len(raw)}")
    return Response(*struct.unpack("<BBII", raw))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_config(path: Path | None = None) -> dict:
    cfg_path = Path(path) if path is not None else CONFIG
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _resolve_input_side(n_in: int | None, cfg: dict | None = None) -> int:
    if n_in is None:
        c = cfg if cfg is not None else load_config()
        return int(c["common"]["input_size"])
    side = int(round(n_in ** 0.5))
    if side * side != n_in:
        raise ValueError(f"input size {n_in} is not a square image")
    return side


def mnist_test_images(
    n: int,
    n_in: int | None = None,
    seed: int | None = None,
    cfg: dict | None = None,
) -> Iterator[tuple[bytes, int]]:
    """Yield (pixel bytes, label) for n MNIST test images using shared sw/ preprocessing."""
    _ensure_sw_path()
    from common.datasets import load_mnist  # lazy import (requires torchvision/PIL)

    side = _resolve_input_side(n_in, cfg)
    imgs, labels = load_mnist(train=False, input_size=side, download=False)

    idx = list(range(len(imgs)))
    if seed is not None:
        random.Random(seed).shuffle(idx)

    for i in idx[:n]:
        yield imgs[i].tobytes(), int(labels[i])


def random_images(
    n: int,
    n_in: int,
    seed: int | None = None,
    density: float = 1.0,
) -> Iterator[tuple[bytes, int]]:
    if not (0.0 <= density <= 1.0):
        raise ValueError(f"density must be in [0.0, 1.0], got {density}")
    rng = random.Random(seed) if seed is not None else random
    if density == 1.0:
        for _ in range(n):
            yield bytes(rng.randrange(256) for _ in range(n_in)), -1
        return
    for _ in range(n):
        yield bytes(
            rng.randrange(1, 256) if rng.random() < density else 0
            for _ in range(n_in)
        ), -1


def nmnist_test_events(
    n: int,
    timesteps: int | None = None,
    input_size: int | None = None,
    seed: int | None = None,
    cfg: dict | None = None,
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield (events_u16, label) for n N-MNIST test samples via shared sw/ preprocessing."""
    _ensure_sw_path()
    from common.datasets import load_nmnist  # lazy import (requires tonic)
    from common.encoding import spikes_to_events

    if timesteps is None or input_size is None:
        c = cfg if cfg is not None else load_config()
        if timesteps is None:
            timesteps = int(c["snn"]["timesteps"])
        if input_size is None:
            input_size = int(c["common"]["input_size"])

    limit = n if seed is None else None
    xs, ys = load_nmnist(train=False, timesteps=timesteps, input_size=input_size, limit=limit)

    idx = list(range(len(xs)))
    if seed is not None:
        random.Random(seed).shuffle(idx)

    for i in idx[:n]:
        yield spikes_to_events(xs[i]), int(ys[i])


def mnist_test_events(
    n: int,
    n_in: int | None = None,
    timesteps: int | None = None,
    lfsr_seed: int | None = None,
    seed: int | None = None,
    cfg: dict | None = None,
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield (events_u16, label) by LFSR-encoding MNIST test images into AER events."""
    _ensure_sw_path()
    from common.encoding import rate_encode_lfsr, spikes_to_events

    if n_in is None or timesteps is None or lfsr_seed is None:
        c = cfg if cfg is not None else load_config()
        if n_in is None:
            n_in = int(c["common"]["layers"][0])
        if timesteps is None:
            timesteps = int(c["snn"]["timesteps"])
        if lfsr_seed is None:
            lfsr_seed = int(c["snn"]["lfsr_seed"])

    for img_bytes, label in mnist_test_images(n, n_in, seed=seed, cfg=cfg):
        pixels = np.frombuffer(img_bytes, dtype=np.uint8)
        spikes = rate_encode_lfsr(pixels, timesteps=timesteps, seed=lfsr_seed)
        yield spikes_to_events(spikes), label


def random_events(
    n: int,
    n_in: int,
    timesteps: int = 25,
    lfsr_seed: int = 0xACE1,
    seed: int | None = None,
    density: float = 0.15,
) -> Iterator[tuple[np.ndarray, int]]:
    """Generate sparse MNIST-like random uint8 images and LFSR-encode them into u16 AER events."""
    _ensure_sw_path()
    from common.encoding import rate_encode_lfsr, spikes_to_events

    for img_bytes, label in random_images(n, n_in, seed=seed, density=density):
        pixels = np.frombuffer(img_bytes, dtype=np.uint8)
        spikes = rate_encode_lfsr(pixels, timesteps=timesteps, seed=lfsr_seed)
        yield spikes_to_events(spikes), label


def vector_file_samples(
    path: Path,
    mode: str = "image",
    limit: int | None = None,
) -> Iterator[tuple[bytes | np.ndarray, int]]:
    """Yield samples from a generated golden vector JSON file (e.g. snn_tiny.json)."""
    if mode not in ("image", "events"):
        raise ValueError(f"unsupported mode {mode!r}; expected 'image' or 'events'")

    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = doc.get("samples", [])
    if limit is not None:
        samples = samples[:limit]

    for idx, sample in enumerate(samples):
        label = int(sample.get("label", -1))
        if mode == "image":
            if "input_uint8" not in sample:
                raise ValueError(f"{path}: sample {idx} is missing 'input_uint8'")
            yield bytes(sample["input_uint8"]), label
        else:
            if "events_u16" not in sample:
                raise ValueError(f"{path}: sample {idx} is missing 'events_u16'")
            yield np.asarray(sample["events_u16"], dtype=np.uint16), label


# ---------------------------------------------------------------------------
# Golden-model verification
# ---------------------------------------------------------------------------
@dataclass
class GoldenModel:
    """Pure-NumPy bit-exact golden predictor for exported SNN or ANN weights."""

    model: str
    layers: list[int]
    weights: list[np.ndarray]
    # ANN parameters
    requant_m: list[int] | None = None
    requant_s: list[int] | None = None
    activation_bits: int = 8
    # SNN parameters
    thresholds: list[int] | None = None
    timesteps: int = 25
    leak_shift: int = 3
    reset: str = "subtract"
    lfsr_seed: int = 0xACE1

    def predict_image(self, image: bytes | np.ndarray) -> tuple[int, int]:
        """Run bit-exact golden inference on a uint8 image -> (pred_class, activity)."""
        if isinstance(image, (bytes, bytearray, memoryview)):
            pixels = np.frombuffer(image, dtype=np.uint8)
        else:
            pixels = np.asarray(image, dtype=np.uint8)
        if pixels.size != self.layers[0]:
            raise ValueError(f"expected {self.layers[0]} input pixels, got {pixels.size}")

        _ensure_sw_path()
        if self.model == "ann":
            from ann.golden import ann_forward_golden

            assert self.requant_m is not None and self.requant_s is not None
            tr = ann_forward_golden(
                pixels,
                self.weights,
                self.requant_m,
                self.requant_s,
                activation_bits=self.activation_bits,
            )
            return int(tr.preds), int(tr.activity)

        from common.encoding import rate_encode_lfsr
        from snn.golden import snn_forward_golden

        assert self.thresholds is not None
        spikes = rate_encode_lfsr(pixels, timesteps=self.timesteps, seed=self.lfsr_seed)
        tr = snn_forward_golden(
            spikes,
            self.weights,
            self.thresholds,
            leak_shift=self.leak_shift,
            reset_mechanism=self.reset,
        )
        return int(tr.preds), int(tr.activity)

    def predict_events(self, events: Sequence[int] | np.ndarray) -> tuple[int, int]:
        """Run bit-exact golden SNN inference on u16 AER events -> (pred_class, activity)."""
        if self.model != "snn":
            raise ValueError("AER event mode is only supported for model='snn' (ANN supports 0x01 images only)")

        _ensure_sw_path()
        from common.encoding import events_to_spikes
        from snn.golden import snn_forward_golden

        assert self.thresholds is not None
        spikes = events_to_spikes(
            np.asarray(events, dtype=np.uint16),
            timesteps=self.timesteps,
            n_in=self.layers[0],
        )
        tr = snn_forward_golden(
            spikes,
            self.weights,
            self.thresholds,
            leak_shift=self.leak_shift,
            reset_mechanism=self.reset,
        )
        return int(tr.preds), int(tr.activity)

    def __call__(self, sample: bytes | Sequence[int] | np.ndarray) -> tuple[int, int]:
        if isinstance(sample, (bytes, bytearray, memoryview)):
            return self.predict_image(sample)
        if self.model == "ann" or (isinstance(sample, np.ndarray) and sample.dtype == np.uint8):
            return self.predict_image(sample)
        return self.predict_events(sample)

    @classmethod
    def from_vector_file(cls, path: Path) -> "GoldenModel":
        """Build a GoldenModel directly from a vector JSON file containing weights_q."""
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if "weights_q" not in doc or "layers" not in doc:
            raise ValueError(f"{path}: vector file does not contain 'layers' and 'weights_q'")
        layers = [int(x) for x in doc["layers"]]
        weights = [np.asarray(w, dtype=np.int64) for w in doc["weights_q"]]
        if "thresholds" in doc:
            return cls(
                model="snn",
                layers=layers,
                weights=weights,
                thresholds=[int(t) for t in doc["thresholds"]],
                timesteps=int(doc["timesteps"]),
                leak_shift=int(doc["leak_shift"]),
                reset=str(doc["reset"]),
                lfsr_seed=int(doc["lfsr_seed"]),
            )
        if "requant_m" in doc and "requant_s" in doc:
            return cls(
                model="ann",
                layers=layers,
                weights=weights,
                requant_m=[int(m) for m in doc["requant_m"]],
                requant_s=[int(s) for s in doc["requant_s"]],
                activation_bits=int(doc.get("activation_bits", 8)),
            )
        raise ValueError(f"{path}: could not infer SNN or ANN parameters from vector file")


def load_golden_model(
    model: str,
    cfg: dict | None = None,
    weights_dir: Path | None = None,
) -> GoldenModel:
    """Load exported weights/*.hex and config/network.json into a pure-NumPy GoldenModel."""
    if model not in ("snn", "ann"):
        raise ValueError(f"unsupported model {model!r}; expected 'snn' or 'ann'")

    _ensure_sw_path()
    from common.export import read_layer_weights

    c = cfg if cfg is not None else load_config()
    w_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS

    common = c["common"]
    layers = [int(x) for x in common["layers"]]
    if len(layers) < 2:
        raise ValueError(f"expected at least 2 layer sizes, got {layers}")
    num_pe = int(common.get("num_pe", 1))
    weight_bits = int(common.get("weight_bits", 8))
    activation_bits = int(common.get("activation_bits", 8))

    num_weight_layers = len(layers) - 1
    weights = [
        read_layer_weights(
            w_dir,
            net=model,
            layer_idx_1based=idx + 1,
            n_out=layers[idx + 1],
            n_in=layers[idx],
            num_pe=num_pe,
            weight_bits=weight_bits,
        )
        for idx in range(num_weight_layers)
    ]

    export_cfg = c.get("export", {})
    if model == "snn":
        snn_cfg = c["snn"]
        thresholds = export_cfg.get("snn", {}).get("threshold")
        if not thresholds or len(thresholds) != num_weight_layers:
            raise ValueError(
                f"export.snn.threshold must have {num_weight_layers} entries, got {thresholds!r}"
            )
        return GoldenModel(
            model="snn",
            layers=layers,
            weights=weights,
            thresholds=[int(t) for t in thresholds],
            timesteps=int(snn_cfg["timesteps"]),
            leak_shift=int(snn_cfg["leak_shift"]),
            reset=str(snn_cfg["reset"]),
            lfsr_seed=int(snn_cfg["lfsr_seed"]),
        )

    ann_exp = export_cfg.get("ann", {})
    requant_m = ann_exp.get("requant_m")
    requant_s = ann_exp.get("requant_s")
    expected_hidden = num_weight_layers - 1
    if (
        requant_m is None
        or requant_s is None
        or len(requant_m) != expected_hidden
        or len(requant_s) != expected_hidden
    ):
        raise ValueError(
            f"export.ann.requant_m and requant_s must each have {expected_hidden} entries, "
            f"got requant_m={requant_m!r}, requant_s={requant_s!r}"
        )
    return GoldenModel(
        model="ann",
        layers=layers,
        weights=weights,
        requant_m=[int(m) for m in requant_m],
        requant_s=[int(s) for s in requant_s],
        activation_bits=activation_bits,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def expected_class(image: bytes, label: int, expect: str) -> int:
    if expect == "dummy":
        return sum(image) % 10
    return label


@dataclass
class EvalResult:
    rows: list[dict]
    accuracy: float
    errors: int
    cycles: list[int]
    activity: list[int]
    wall_s: float
    golden_checked: int = 0
    golden_matches: int = 0
    golden_mismatches: int = 0
    golden_accuracy: float | None = None


def _evaluate_stream(
    samples: Iterable[tuple[Any, int]],
    send_fn: Callable[[Any], Response],
    expect_fn: Callable[[Any, int], int],
    golden_fn: Callable[[Any], tuple[int, int]] | None = None,
    extra_row_fn: Callable[[Any], dict] | None = None,
) -> EvalResult:
    rows, cycles, activity = [], [], []
    correct = errors = 0
    golden_checked = golden_matches = golden_mismatches = golden_correct = 0
    t0 = time.perf_counter()

    for k, (sample, label) in enumerate(samples):
        r = send_fn(sample)
        exp = expect_fn(sample, label)
        ok = r.status == STATUS_OK and r.cls == exp
        if r.status != STATUS_OK:
            errors += 1
        else:
            cycles.append(r.cycles)
            activity.append(r.activity)
        correct += int(ok)
        row: dict[str, Any] = {
            "index": k,
            "label": label,
            "expected": exp,
            "predicted": r.cls,
            "correct": int(ok),
            "status": r.status,
            "cycles": r.cycles,
            "activity": r.activity,
        }
        if extra_row_fn is not None:
            row.update(extra_row_fn(sample))
        if golden_fn is not None:
            g_pred, g_act = golden_fn(sample)
            g_match = (r.status == STATUS_OK) and (r.cls == g_pred) and (r.activity == g_act)
            golden_checked += 1
            if g_match:
                golden_matches += 1
            else:
                golden_mismatches += 1
            golden_correct += int(g_pred == exp)
            row["golden_pred"] = int(g_pred)
            row["golden_activity"] = int(g_act)
            row["golden_match"] = int(g_match)
        rows.append(row)

    n = len(rows)
    return EvalResult(
        rows=rows,
        accuracy=correct / n if n else 0.0,
        errors=errors,
        cycles=cycles,
        activity=activity,
        wall_s=time.perf_counter() - t0,
        golden_checked=golden_checked,
        golden_matches=golden_matches,
        golden_mismatches=golden_mismatches,
        golden_accuracy=(golden_correct / golden_checked) if golden_checked else None,
    )


def evaluate(
    port,
    samples: Iterable[tuple[bytes, int]],
    expect: str = "label",
    golden_fn: Callable[[bytes], tuple[int, int]] | GoldenModel | None = None,
) -> EvalResult:
    """Evaluate a stream of (image_bytes, label) over CMD_IMAGE (0x01)."""
    g_fn = golden_fn.predict_image if isinstance(golden_fn, GoldenModel) else golden_fn
    return _evaluate_stream(
        samples=samples,
        send_fn=lambda img: classify(port, img),
        expect_fn=lambda img, lbl: expected_class(img, lbl, expect),
        golden_fn=g_fn,
    )


def evaluate_events(
    port,
    samples: Iterable[tuple[Sequence[int] | np.ndarray, int]],
    expect: str = "label",
    golden_fn: Callable[[Sequence[int] | np.ndarray], tuple[int, int]] | GoldenModel | None = None,
) -> EvalResult:
    """Evaluate a stream of (events_u16, label) over CMD_EVENTS (0x02)."""
    if expect != "label":
        raise ValueError(f"expect={expect!r} is not supported for AER event mode; use 'label'")
    g_fn = golden_fn.predict_events if isinstance(golden_fn, GoldenModel) else golden_fn
    return _evaluate_stream(
        samples=samples,
        send_fn=lambda ev: classify_events(port, ev),
        expect_fn=lambda _ev, lbl: lbl,
        golden_fn=g_fn,
        extra_row_fn=lambda ev: {"num_events": len(ev)},
    )


def summarize(res: EvalResult, clock_hz: int) -> str:
    n = len(res.rows)
    unlabeled = n > 0 and all(row["expected"] < 0 for row in res.rows)
    lines = [
        f"Images:    {n}  (protocol errors: {res.errors})",
        "Accuracy:  n/a (unlabeled)" if unlabeled else f"Accuracy:  {100 * res.accuracy:.2f} %",
    ]
    if res.golden_checked:
        lines.append(
            f"Golden:    {res.golden_matches}/{res.golden_checked} bit-exact "
            f"({res.golden_mismatches} mismatches)"
        )
        if res.golden_accuracy is not None:
            lines.append(
                "Golden accuracy: n/a (unlabeled)"
                if unlabeled
                else f"Golden accuracy: {100 * res.golden_accuracy:.2f} %"
            )
    if res.cycles:
        us = [c / clock_hz * 1e6 for c in res.cycles]
        mean_us = statistics.mean(us)
        p95_us = sorted(us)[max(0, int(0.95 * len(us)) - 1)]
        throughput = (1e6 / mean_us) if mean_us > 0 else 0.0
        lines += [
            f"Cycles:    mean {statistics.mean(res.cycles):.0f}  "
            f"min {min(res.cycles)}  max {max(res.cycles)}",
            f"Latency:   mean {mean_us:.2f} us  min {min(us):.2f}  max {max(us):.2f}  "
            f"p95 {p95_us:.2f}  @ {clock_hz / 1e6:.0f} MHz",
            f"Throughput (compute only): {throughput:,.0f} inferences/s",
            f"Activity:  mean {statistics.mean(res.activity):.0f}",
        ]
    if res.wall_s > 0:
        lines.append(f"Wall time: {res.wall_s:.1f} s incl. UART ({n / res.wall_s:.1f} img/s)")
    return "\n".join(lines)


def write_csv(res: EvalResult, path: Path) -> None:
    if not res.rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res.rows[0].keys()))
        w.writeheader()
        w.writerows(res.rows)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------
def _resolve_mode_and_validate(
    dataset: str,
    mode: str | None,
    model: str | None,
    vectors: Path | None,
) -> str:
    """Resolve wire mode ('image' or 'events') and reject invalid ANN + event combinations."""
    if vectors is not None:
        if mode is not None:
            resolved = mode
        elif dataset in ("nmnist", "mnist-events"):
            resolved = "events"
        else:
            doc = json.loads(vectors.read_text(encoding="utf-8"))
            first = (doc.get("samples") or [{}])[0]
            resolved = (
                "events"
                if ("input_uint8" not in first and "events_u16" in first)
                else "image"
            )
    elif dataset in ("nmnist", "mnist-events"):
        if mode == "image":
            raise ValueError(f"--dataset {dataset} produces AER events and cannot use --mode image")
        resolved = "events"
    else:  # mnist or random
        resolved = mode or "image"

    if resolved == "events" and model == "ann":
        raise ValueError(
            "ANN only supports image mode (0x01); AER event datasets/mode require --model snn"
        )
    return resolved


def _build_samples(
    dataset: str,
    mode: str,
    n: int | None,
    cfg: dict,
    seed: int | None,
    vectors: Path | None,
) -> Iterable[tuple[Any, int]]:
    if vectors is not None:
        return vector_file_samples(vectors, mode=mode, limit=n)

    count = 5 if n is None else n
    n_in = int(cfg["common"]["layers"][0])
    input_size = int(cfg["common"]["input_size"])
    snn_cfg = cfg["snn"]
    timesteps = int(snn_cfg["timesteps"])
    lfsr_seed = int(snn_cfg["lfsr_seed"])

    if dataset == "mnist":
        if mode == "events":
            return mnist_test_events(count, n_in, timesteps, lfsr_seed, seed=seed, cfg=cfg)
        return mnist_test_images(count, n_in, seed=seed, cfg=cfg)
    if dataset == "nmnist":
        return nmnist_test_events(count, timesteps, input_size, seed=seed, cfg=cfg)
    if dataset == "mnist-events":
        return mnist_test_events(count, n_in, timesteps, lfsr_seed, seed=seed, cfg=cfg)
    if dataset == "random":
        if mode == "events":
            return random_events(count, n_in, timesteps, lfsr_seed, seed=seed)
        return random_images(count, n_in, seed=seed)
    raise ValueError(f"unsupported dataset {dataset!r}")


def _load_cli_golden(
    model: str,
    cfg: dict,
    weights_dir: Path | None,
    vectors: Path | None,
) -> GoldenModel:
    if vectors is not None and weights_dir is None:
        doc = json.loads(vectors.read_text(encoding="utf-8"))
        if "weights_q" in doc:
            gm = GoldenModel.from_vector_file(vectors)
            if gm.model != model:
                raise ValueError(
                    f"vector file {vectors} is for model={gm.model!r}, not --model {model!r}"
                )
            return gm
    return load_golden_model(model, cfg=cfg, weights_dir=weights_dir)


def _format_mismatches(res: EvalResult, max_show: int = 10) -> str:
    bad = [row for row in res.rows if not row.get("golden_match", 1)]
    if not bad:
        return ""
    lines = [f"First {min(len(bad), max_show)} golden mismatch(es):"]
    for row in bad[:max_show]:
        lines.append(
            f"  sample[{row['index']}]: hw=(cls={row['predicted']}, act={row['activity']}, "
            f"status=0x{row['status']:02X}) != golden=(cls={row['golden_pred']}, "
            f"act={row['golden_activity']})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("port", help="e.g. COM5 or /dev/ttyUSB1")
    p.add_argument("cmd", choices=["ping", "classify", "eval", "verify"])
    p.add_argument(
        "--n",
        type=int,
        default=None,
        help="number of samples (default: 5, or all samples when using --vectors)",
    )
    p.add_argument("--board", choices=sorted(BOARD_CLOCK_HZ), default="basys3")
    p.add_argument(
        "--expect",
        choices=["label", "dummy"],
        default="label",
        help="compare with dataset labels, or with the dummy accelerator's sum mod 10",
    )
    p.add_argument(
        "--model",
        choices=["snn", "ann"],
        default=None,
        help="accelerator model for golden verification (required for verify)",
    )
    p.add_argument(
        "--dataset",
        choices=["mnist", "nmnist", "mnist-events", "random"],
        default=None,
        help="input dataset (default: random for classify, mnist for eval/verify)",
    )
    p.add_argument(
        "--mode",
        choices=["image", "events"],
        default=None,
        help="override UART protocol mode (0x01 image vs 0x02 events)",
    )
    p.add_argument(
        "--vectors",
        type=Path,
        default=None,
        help="path to a golden vector JSON file (e.g. sw/data/vectors/snn_mnist.json)",
    )
    p.add_argument(
        "--verify-golden",
        action="store_true",
        help="verify class and activity bit-for-bit against exported weights + Python golden model",
    )
    p.add_argument(
        "--accel",
        default=None,
        help="name used in the CSV file (default: from --model or --expect)",
    )
    p.add_argument("--config", type=Path, default=None, help="path to config/network.json")
    p.add_argument("--weights-dir", type=Path, default=None, help="path to weights/*.hex directory")
    p.add_argument("--out", type=Path, default=None, help="optional CSV output path")
    p.add_argument("--seed", type=int, default=None, help="RNG/shuffle seed")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--timeout", type=float, default=2.0, help="serial read timeout in seconds")
    args = p.parse_args(argv)

    cfg = load_config(args.config)

    # Infer model for golden verification if --accel names snn/ann
    inferred_model = args.model or (args.accel if args.accel in ("snn", "ann") else None)
    dataset = args.dataset or ("random" if args.cmd == "classify" else "mnist")

    if args.cmd == "verify":
        if inferred_model is None:
            p.error("verify requires --model {snn,ann} (or --accel snn|ann)")
    elif args.cmd == "eval" and args.verify_golden:
        if inferred_model is None:
            p.error("--verify-golden requires --model {snn,ann} (or --accel snn|ann)")

    try:
        mode = _resolve_mode_and_validate(dataset, args.mode, inferred_model, args.vectors)
    except ValueError as exc:
        p.error(str(exc))

    if mode == "events" and args.expect == "dummy":
        p.error("--expect dummy is only supported in image mode (0x01), not AER event mode")

    import serial  # pyserial; imported here so tests don't need it

    with serial.Serial(args.port, args.baud, timeout=args.timeout) as port:
        if args.cmd == "ping":
            ok = ping(port)
            print("pong" if ok else "no answer")
            return 0 if ok else 1

        if args.cmd == "classify":
            samples = _build_samples(dataset, mode, args.n, cfg, args.seed, args.vectors)
            for k, (sample, _) in enumerate(samples):
                if mode == "events":
                    r = classify_events(port, sample)
                    print(f"{k}: {r}  (events={len(sample)})")
                else:
                    r = classify(port, sample)
                    print(f"{k}: {r}  (dummy expects {sum(sample) % 10})")
            return 0

        if args.cmd == "verify":
            if not ping(port):
                print("ping failed: no answer from board", file=sys.stderr)
                return 1
            assert inferred_model is not None
            golden = _load_cli_golden(inferred_model, cfg, args.weights_dir, args.vectors)
            samples = _build_samples(dataset, mode, args.n, cfg, args.seed, args.vectors)
            if mode == "events":
                res = evaluate_events(port, samples, expect="label", golden_fn=golden)
            else:
                res = evaluate(port, samples, expect=args.expect, golden_fn=golden)

            print(summarize(res, BOARD_CLOCK_HZ[args.board]))
            if res.golden_mismatches > 0:
                print(_format_mismatches(res), file=sys.stderr)
            if args.out is not None:
                write_csv(res, args.out)
                try:
                    disp = args.out.relative_to(REPO)
                except ValueError:
                    disp = args.out
                print(f"Per-image results: {disp}")
            ok = len(res.rows) > 0 and res.errors == 0 and res.golden_mismatches == 0
            return 0 if ok else 1

        # eval
        golden = (
            _load_cli_golden(inferred_model, cfg, args.weights_dir, args.vectors)
            if args.verify_golden
            else None
        )
        samples = _build_samples(dataset, mode, args.n, cfg, args.seed, args.vectors)
        if mode == "events":
            res = evaluate_events(port, samples, expect=args.expect, golden_fn=golden)
        else:
            res = evaluate(port, samples, expect=args.expect, golden_fn=golden)

        print(summarize(res, BOARD_CLOCK_HZ[args.board]))
        if res.golden_mismatches > 0:
            print(_format_mismatches(res), file=sys.stderr)
        accel = args.accel or args.model or ("dummy" if args.expect == "dummy" else "accel")
        out = args.out if args.out is not None else (RESULTS / f"onboard_{accel}_{args.board}.csv")
        write_csv(res, out)
        try:
            disp = out.relative_to(REPO)
        except ValueError:
            disp = out
        print(f"Per-image results: {disp}")
        return 0 if (res.errors == 0 and res.golden_mismatches == 0) else 1


if __name__ == "__main__":
    sys.exit(main())

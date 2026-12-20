"""Talk to the FPGA over UART (protocol in docs/spec.md).

    python host/fpga_link.py COM5 ping
    python host/fpga_link.py COM5 classify --n 5             # random images
    python host/fpga_link.py COM5 eval --n 1000              # MNIST test set, accuracy + latency
    python host/fpga_link.py COM5 eval --n 200 --expect dummy --board pynqz2

`eval` prints accuracy and latency statistics and writes one row per image to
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
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "network.json"
RESULTS = REPO / "results"

BOARD_CLOCK_HZ = {"basys3": 100_000_000, "pynqz2": 125_000_000}

CMD_IMAGE = 0x01
CMD_PING = 0x7F
STATUS_OK = 0x00
RESP_LEN = 10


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


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_config() -> dict:
    return json.loads(CONFIG.read_text())


def mnist_test_images(n: int, n_in: int, seed: int | None = None) -> Iterator[tuple[bytes, int]]:
    """Yield (pixel bytes, label) for n MNIST test images, sized to n_in (784 or 256)."""
    sys.path.insert(0, str(REPO / "sw"))
    from common.paths import data_dir  # noqa: E402
    from torchvision import datasets  # noqa: E402

    ds = datasets.MNIST(root=data_dir(), train=False, download=False)
    side = int(round(n_in ** 0.5))
    if side * side != n_in:
        raise ValueError(f"input size {n_in} is not a square image")

    idx = list(range(len(ds)))
    if seed is not None:
        random.Random(seed).shuffle(idx)

    for i in idx[:n]:
        img, label = ds[i]
        if side != 28:
            # TODO: use the shared preprocessing from sw/ once #6 is done, so it matches training.
            img = img.resize((side, side))
        yield img.tobytes(), int(label)


def random_images(n: int, n_in: int) -> Iterator[tuple[bytes, int]]:
    for _ in range(n):
        yield bytes(random.randrange(256) for _ in range(n_in)), -1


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


def evaluate(port, samples: Iterable[tuple[bytes, int]], expect: str = "label") -> EvalResult:
    rows, cycles, activity = [], [], []
    correct = errors = 0
    t0 = time.perf_counter()

    for k, (img, label) in enumerate(samples):
        r = classify(port, img)
        exp = expected_class(img, label, expect)
        ok = r.status == STATUS_OK and r.cls == exp
        if r.status != STATUS_OK:
            errors += 1
        else:
            cycles.append(r.cycles)
            activity.append(r.activity)
        correct += ok
        rows.append({
            "index": k, "label": label, "expected": exp, "predicted": r.cls,
            "correct": int(ok), "status": r.status, "cycles": r.cycles, "activity": r.activity,
        })

    n = len(rows)
    return EvalResult(rows, correct / n if n else 0.0, errors, cycles, activity,
                      time.perf_counter() - t0)


def summarize(res: EvalResult, clock_hz: int) -> str:
    n = len(res.rows)
    lines = [f"Images:    {n}  (protocol errors: {res.errors})",
             f"Accuracy:  {100 * res.accuracy:.2f} %"]
    if res.cycles:
        us = [c / clock_hz * 1e6 for c in res.cycles]
        mean_us = statistics.mean(us)
        p95_us = sorted(us)[max(0, int(0.95 * len(us)) - 1)]
        lines += [
            f"Cycles:    mean {statistics.mean(res.cycles):.0f}  "
            f"min {min(res.cycles)}  max {max(res.cycles)}",
            f"Latency:   mean {mean_us:.2f} us  min {min(us):.2f}  max {max(us):.2f}  "
            f"p95 {p95_us:.2f}  @ {clock_hz / 1e6:.0f} MHz",
            f"Throughput (compute only): {1e6 / mean_us:,.0f} inferences/s",
            f"Activity:  mean {statistics.mean(res.activity):.0f}",
        ]
    lines.append(f"Wall time: {res.wall_s:.1f} s incl. UART ({n / res.wall_s:.1f} img/s)"
                 if res.wall_s > 0 else "")
    return "\n".join(lines)


def write_csv(res: EvalResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res.rows[0].keys()))
        w.writeheader()
        w.writerows(res.rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("port", help="e.g. COM5 or /dev/ttyUSB1")
    p.add_argument("cmd", choices=["ping", "classify", "eval"])
    p.add_argument("--n", type=int, default=5, help="number of images")
    p.add_argument("--board", choices=sorted(BOARD_CLOCK_HZ), default="basys3")
    p.add_argument("--expect", choices=["label", "dummy"], default="label",
                   help="compare with MNIST labels, or with the dummy accelerator's sum mod 10")
    p.add_argument("--accel", default=None, help="name used in the CSV file (default: from --expect)")
    p.add_argument("--seed", type=int, default=None, help="shuffle the test set with this seed")
    p.add_argument("--baud", type=int, default=115200)
    args = p.parse_args(argv)

    import serial  # pyserial; imported here so tests don't need it

    n_in = load_config()["common"]["layers"][0]

    with serial.Serial(args.port, args.baud, timeout=2) as port:
        if args.cmd == "ping":
            ok = ping(port)
            print("pong" if ok else "no answer")
            return 0 if ok else 1

        if args.cmd == "classify":
            for k, (img, _) in enumerate(random_images(args.n, n_in)):
                r = classify(port, img)
                print(f"{k}: {r}  (dummy expects {sum(img) % 10})")
            return 0

        # eval
        res = evaluate(port, mnist_test_images(args.n, n_in, args.seed), args.expect)
        print(summarize(res, BOARD_CLOCK_HZ[args.board]))
        accel = args.accel or ("dummy" if args.expect == "dummy" else "accel")
        out = RESULTS / f"onboard_{accel}_{args.board}.csv"
        write_csv(res, out)
        print(f"Per-image results: {out.relative_to(REPO)}")
        return 0 if res.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
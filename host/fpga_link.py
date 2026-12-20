"""Talk to the FPGA over UART (protocol in docs/spec.md).

    python host/fpga_link.py COM5 ping
    python host/fpga_link.py COM5 classify --n 20
"""

import argparse
import json
import random
import struct
import sys
from pathlib import Path

import serial

CONFIG = Path(__file__).resolve().parents[1] / "config" / "network.json"


def ping(port: serial.Serial) -> bool:
    port.write(b"\x7f")
    return port.read(1) == b"\x7f"


def classify(port: serial.Serial, image: bytes) -> dict:
    port.write(b"\x01" + image)
    raw = port.read(10)
    if len(raw) != 10:
        raise TimeoutError(f"expected 10 bytes, got {len(raw)}")
    status, cls, cycles, activity = struct.unpack("<BBII", raw)
    return {"status": status, "class": cls, "cycles": cycles, "activity": activity}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("port", help="e.g. COM5 or /dev/ttyUSB1")
    p.add_argument("cmd", choices=["ping", "classify"])
    p.add_argument("--n", type=int, default=5, help="number of random images")
    p.add_argument("--baud", type=int, default=115200)
    args = p.parse_args()

    n_in = json.loads(CONFIG.read_text())["common"]["layers"][0]

    with serial.Serial(args.port, args.baud, timeout=2) as port:
        if args.cmd == "ping":
            ok = ping(port)
            print("pong" if ok else "no answer")
            return 0 if ok else 1

        for k in range(args.n):
            img = bytes(random.randrange(256) for _ in range(n_in))
            r = classify(port, img)
            expected = sum(img) % 10  # DummyAccel only
            print(f"{k}: {r}  (dummy expects {expected})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
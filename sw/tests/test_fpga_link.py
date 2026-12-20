"""Tests for host/fpga_link.py against a fake serial port that behaves like DummyAccel.

No board, pyserial or dataset needed.
"""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "host"))
import fpga_link  # noqa: E402


class FakeDummyBoard:
    """Answers the UART protocol like HostProtocol + DummyAccel."""

    def __init__(self, n_in: int, wrong_every: int = 0):
        self.n_in = n_in
        self.wrong_every = wrong_every
        self.count = 0
        self.out = b""

    def reset_input_buffer(self):
        self.out = b""

    def write(self, data: bytes):
        cmd = data[0]
        if cmd == fpga_link.CMD_PING:
            self.out += bytes([fpga_link.CMD_PING])
        elif cmd == fpga_link.CMD_IMAGE:
            img = data[1:]
            assert len(img) == self.n_in
            self.count += 1
            cls = sum(img) % 10
            if self.wrong_every and self.count % self.wrong_every == 0:
                cls = (cls + 1) % 10
            self.out += struct.pack("<BBII", 0, cls, self.n_in + 1, self.n_in)
        else:
            self.out += bytes([0xEE]) + bytes(9)

    def read(self, n: int) -> bytes:
        data, self.out = self.out[:n], self.out[n:]
        return data


def test_ping():
    assert fpga_link.ping(FakeDummyBoard(16))


def test_classify_parses_response():
    board = FakeDummyBoard(16)
    img = bytes(range(1, 17))  # sum 136
    r = fpga_link.classify(board, img)
    assert (r.status, r.cls, r.cycles, r.activity) == (0, 6, 17, 16)


def test_classify_timeout():
    class Silent(FakeDummyBoard):
        def write(self, data):
            pass

    with pytest.raises(TimeoutError):
        fpga_link.classify(Silent(16), bytes(16))


def test_eval_dummy_all_correct():
    board = FakeDummyBoard(16)
    res = fpga_link.evaluate(board, fpga_link.random_images(20, 16), expect="dummy")
    assert res.accuracy == 1.0
    assert res.errors == 0
    assert res.cycles == [17] * 20
    assert len(res.rows) == 20


def test_eval_counts_mistakes():
    board = FakeDummyBoard(16, wrong_every=4)
    res = fpga_link.evaluate(board, fpga_link.random_images(20, 16), expect="dummy")
    assert res.accuracy == pytest.approx(15 / 20)


def test_summary_and_csv(tmp_path):
    board = FakeDummyBoard(16)
    res = fpga_link.evaluate(board, fpga_link.random_images(10, 16), expect="dummy")
    text = fpga_link.summarize(res, clock_hz=100_000_000)
    assert "Accuracy:  100.00 %" in text
    assert "0.17 us" in text  # 17 cycles at 100 MHz

    out = tmp_path / "r.csv"
    fpga_link.write_csv(res, out)
    lines = out.read_text().strip().splitlines()
    assert lines[0].startswith("index,label,expected,predicted,correct")
    assert len(lines) == 11
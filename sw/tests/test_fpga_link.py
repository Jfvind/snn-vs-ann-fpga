"""Tests for host/fpga_link.py against fake UART boards (Dummy, SNN, ANN).

No board, pyserial, PyTorch, or downloaded dataset needed.
"""

import copy
import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "host"))
import fpga_link  # noqa: E402


# ---------------------------------------------------------------------------
# Existing DummyAccel fake board & tests (preserved unchanged for compatibility)
# ---------------------------------------------------------------------------
class FakeDummyBoard:
    """Answers the UART protocol like HostProtocol + DummyAccel."""

    def __init__(self, n_in: int, wrong_every: int = 0):
        self.n_in = n_in
        self.wrong_every = wrong_every
        self.count = 0
        self.out = b""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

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


# ---------------------------------------------------------------------------
# Fake SNN & ANN boards speaking the real UART protocol (0x7F, 0x01, 0x02)
# ---------------------------------------------------------------------------
class FakeSnnBoard:
    """UART-protocol SNN accelerator backed by sw/snn/golden.py."""

    def __init__(
        self,
        golden: fpga_link.GoldenModel,
        *,
        corrupt_cls_at: int | None = None,
        corrupt_activity_at: int | None = None,
        fail_ping: bool = False,
        cycles_per_call: int = 12345,
    ):
        assert golden.model == "snn"
        self.golden = golden
        self.corrupt_cls_at = corrupt_cls_at
        self.corrupt_activity_at = corrupt_activity_at
        self.fail_ping = fail_ping
        self.cycles_per_call = cycles_per_call
        self.calls = 0
        self.written: list[bytes] = []
        self.out = b""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def reset_input_buffer(self):
        self.out = b""

    def write(self, data: bytes):
        self.written.append(data)
        cmd = data[0]
        if cmd == fpga_link.CMD_PING:
            if not self.fail_ping:
                self.out += bytes([fpga_link.CMD_PING])
            return

        if cmd == fpga_link.CMD_IMAGE:
            img = data[1:]
            assert len(img) == self.golden.layers[0]
            pred, act = self.golden.predict_image(img)
        elif cmd == fpga_link.CMD_EVENTS:
            count = struct.unpack_from("<H", data, 1)[0]
            assert len(data) == 3 + 2 * count
            events = struct.unpack_from(f"<{count}H", data, 3) if count else ()
            pred, act = self.golden.predict_events(events)
        else:
            self.out += bytes([0xEE]) + bytes(9)
            return

        idx = self.calls
        self.calls += 1
        if self.corrupt_cls_at is not None and idx == self.corrupt_cls_at:
            pred = (pred + 1) % self.golden.layers[-1]
        if self.corrupt_activity_at is not None and idx == self.corrupt_activity_at:
            act += 1
        self.out += struct.pack("<BBII", fpga_link.STATUS_OK, pred, self.cycles_per_call, act)

    def read(self, n: int) -> bytes:
        data, self.out = self.out[:n], self.out[n:]
        return data


class FakeAnnBoard:
    """UART-protocol ANN accelerator backed by sw/ann/golden.py (0x01 only)."""

    def __init__(
        self,
        golden: fpga_link.GoldenModel,
        *,
        corrupt_cls_at: int | None = None,
        corrupt_activity_at: int | None = None,
        fail_ping: bool = False,
        cycles_per_call: int = 102000,
    ):
        assert golden.model == "ann"
        self.golden = golden
        self.corrupt_cls_at = corrupt_cls_at
        self.corrupt_activity_at = corrupt_activity_at
        self.fail_ping = fail_ping
        self.cycles_per_call = cycles_per_call
        self.calls = 0
        self.written: list[bytes] = []
        self.out = b""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def reset_input_buffer(self):
        self.out = b""

    def write(self, data: bytes):
        self.written.append(data)
        cmd = data[0]
        if cmd == fpga_link.CMD_PING:
            if not self.fail_ping:
                self.out += bytes([fpga_link.CMD_PING])
            return

        if cmd == fpga_link.CMD_IMAGE:
            img = data[1:]
            assert len(img) == self.golden.layers[0]
            pred, act = self.golden.predict_image(img)
        else:
            # ANN does not support CMD_EVENTS (0x02) or unknown commands
            self.out += bytes([0xEE]) + bytes(9)
            return

        idx = self.calls
        self.calls += 1
        if self.corrupt_cls_at is not None and idx == self.corrupt_cls_at:
            pred = (pred + 1) % self.golden.layers[-1]
        if self.corrupt_activity_at is not None and idx == self.corrupt_activity_at:
            act += 1
        self.out += struct.pack("<BBII", fpga_link.STATUS_OK, pred, self.cycles_per_call, act)

    def read(self, n: int) -> bytes:
        data, self.out = self.out[:n], self.out[n:]
        return data


def _install_fake_serial(monkeypatch, board):
    """Monkeypatch `serial` module so `fpga_link.main` opens `board` without pyserial."""
    fake_serial = types.ModuleType("serial")
    calls = []

    def serial_factory(port, baud, timeout=2):
        calls.append((port, baud, timeout))
        return board

    fake_serial.Serial = serial_factory
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    return calls


# ---------------------------------------------------------------------------
# AER Event Protocol (0x02) tests
# ---------------------------------------------------------------------------
def test_classify_events_wire_format_and_parse():
    class RecordingPort:
        def __init__(self):
            self.sent = b""
            self.out = struct.pack("<BBII", 0x00, 7, 4321, 9876)

        def write(self, data: bytes):
            self.sent += data

        def read(self, n: int) -> bytes:
            d, self.out = self.out[:n], self.out[n:]
            return d

    port = RecordingPort()
    events = np.array([0x0007, 0x0401, 0xFC0F], dtype=np.uint16)
    r = fpga_link.classify_events(port, events)

    assert (r.status, r.cls, r.cycles, r.activity) == (0, 7, 4321, 9876)
    expected_wire = struct.pack("<BHHHH", fpga_link.CMD_EVENTS, 3, 0x0007, 0x0401, 0xFC0F)
    assert port.sent == expected_wire


def test_classify_events_empty_stream():
    class RecordingPort:
        def __init__(self):
            self.sent = b""
            self.out = struct.pack("<BBII", 0x00, 0, 50, 0)

        def write(self, data: bytes):
            self.sent += data

        def read(self, n: int) -> bytes:
            d, self.out = self.out[:n], self.out[n:]
            return d

    port = RecordingPort()
    r = fpga_link.classify_events(port, [])
    assert port.sent == b"\x02\x00\x00"
    assert (r.status, r.cls, r.cycles, r.activity) == (0, 0, 50, 0)


def test_classify_events_out_of_range_guards():
    board = FakeDummyBoard(16)
    with pytest.raises(ValueError, match="out of u16 range"):
        fpga_link.classify_events(board, [-1])
    with pytest.raises(ValueError, match="out of u16 range"):
        fpga_link.classify_events(board, [0x10000])
    with pytest.raises(ValueError, match="exceeds u16 maximum"):
        fpga_link.classify_events(board, [0] * 0x10000)
    with pytest.raises(ValueError, match="1D event array"):
        fpga_link.classify_events(board, np.zeros((2, 2), dtype=np.uint16))


def test_classify_events_timeout():
    class SilentPort:
        def write(self, data: bytes):
            pass

        def read(self, n: int) -> bytes:
            return b"\x00\x01"  # truncated (< 10 bytes)

    with pytest.raises(TimeoutError):
        fpga_link.classify_events(SilentPort(), [1, 2, 3])


def test_classify_events_warns_above_event_ram_depth():
    class OkPort:
        def __init__(self):
            self.out = struct.pack("<BBII", 0, 0, 100, 0)

        def write(self, data: bytes):
            pass

        def read(self, n: int) -> bytes:
            d, self.out = self.out[:n], self.out[n:]
            return d

    big_stream = np.zeros(fpga_link.SNN_MAX_EVENTS + 1, dtype=np.uint16)
    with pytest.warns(RuntimeWarning, match="eventRam depth"):
        r = fpga_link.classify_events(OkPort(), big_stream)
    assert r.status == fpga_link.STATUS_OK


# ---------------------------------------------------------------------------
# Golden model loading against REAL committed weights/*.hex & config/network.json
# ---------------------------------------------------------------------------
def test_load_real_snn_golden_model():
    gm = fpga_link.load_golden_model("snn")
    assert gm.model == "snn"
    assert gm.layers == [784, 128, 10]
    assert gm.timesteps == 25
    assert gm.leak_shift == 3
    assert gm.reset == "subtract"
    assert gm.lfsr_seed == 0xACE1
    assert gm.thresholds == [355, 398]
    assert [w.shape for w in gm.weights] == [(128, 784), (10, 128)]


def test_load_real_ann_golden_model():
    gm = fpga_link.load_golden_model("ann")
    assert gm.model == "ann"
    assert gm.layers == [784, 128, 10]
    assert gm.requant_m == [29234]
    assert gm.requant_s == [26]
    assert gm.activation_bits == 8
    assert [w.shape for w in gm.weights] == [(128, 784), (10, 128)]


def test_load_golden_model_validation_errors():
    cfg = fpga_link.load_config()
    with pytest.raises(ValueError, match="unsupported model"):
        fpga_link.load_golden_model("cnn", cfg=cfg)

    bad_snn = copy.deepcopy(cfg)
    bad_snn["export"]["snn"]["threshold"] = []
    with pytest.raises(ValueError, match="export.snn.threshold"):
        fpga_link.load_golden_model("snn", cfg=bad_snn)

    bad_ann = copy.deepcopy(cfg)
    bad_ann["export"]["ann"]["requant_m"] = []
    with pytest.raises(ValueError, match="export.ann.requant_m"):
        fpga_link.load_golden_model("ann", cfg=bad_ann)


# ---------------------------------------------------------------------------
# End-to-end verification with REAL exported SNN & ANN weights
# ---------------------------------------------------------------------------
def test_real_snn_evaluate_images_and_events_bit_exact(tmp_path):
    golden = fpga_link.load_golden_model("snn")
    board = FakeSnnBoard(golden)

    # 1. Image mode (0x01) on sparse MNIST-like 784-pixel images
    samples_img = list(fpga_link.random_images(5, 784, seed=42, density=0.15))
    res_img = fpga_link.evaluate(board, samples_img, golden_fn=golden)
    assert res_img.errors == 0
    assert res_img.golden_checked == 5
    assert res_img.golden_matches == 5
    assert res_img.golden_mismatches == 0
    assert all(r["golden_match"] == 1 for r in res_img.rows)
    assert all(r["predicted"] == r["golden_pred"] for r in res_img.rows)
    assert all(r["activity"] == r["golden_activity"] for r in res_img.rows)

    summary = fpga_link.summarize(res_img, clock_hz=100_000_000)
    assert "Accuracy:  n/a (unlabeled)" in summary
    assert "Golden:    5/5 bit-exact (0 mismatches)" in summary
    assert "Golden accuracy: n/a (unlabeled)" in summary

    csv_path = tmp_path / "snn_img.csv"
    fpga_link.write_csv(res_img, csv_path)
    header = csv_path.read_text().splitlines()[0]
    assert "golden_pred,golden_activity,golden_match" in header

    # 2. AER event mode (0x02) on the exact same sparse LFSR-encoded images -> identical & <= 8192
    samples_ev = list(
        fpga_link.random_events(5, 784, timesteps=25, lfsr_seed=0xACE1, seed=42, density=0.15)
    )
    res_ev = fpga_link.evaluate_events(board, samples_ev, golden_fn=golden)
    assert res_ev.errors == 0
    assert res_ev.golden_checked == 5
    assert res_ev.golden_matches == 5
    assert res_ev.golden_mismatches == 0
    for r_i, r_e in zip(res_img.rows, res_ev.rows):
        assert r_e["predicted"] == r_i["predicted"]
        assert r_e["activity"] == r_i["activity"]
        assert 0 < r_e["num_events"] <= fpga_link.SNN_MAX_EVENTS


def test_random_events_density_stays_within_event_ram():
    samples = list(fpga_link.random_events(5, 784, 25, seed=0))
    assert len(samples) == 5
    for ev, label in samples:
        assert label == -1
        assert 0 < len(ev) <= fpga_link.SNN_MAX_EVENTS

    with pytest.raises(ValueError, match="density must be in"):
        list(fpga_link.random_events(1, 784, 25, density=-0.1))
    with pytest.raises(ValueError, match="density must be in"):
        list(fpga_link.random_events(1, 784, 25, density=1.5))


def test_summarize_labeled_vs_unlabeled():
    golden = fpga_link.load_golden_model("ann")
    board = FakeAnnBoard(golden)

    # Unlabeled (label == -1) -> n/a (unlabeled)
    unlabeled_samples = list(fpga_link.random_images(3, 784, seed=1))
    res_unlabeled = fpga_link.evaluate(board, unlabeled_samples, golden_fn=golden)
    txt_unlabeled = fpga_link.summarize(res_unlabeled, clock_hz=100_000_000)
    assert "Accuracy:  n/a (unlabeled)" in txt_unlabeled
    assert "Golden accuracy: n/a (unlabeled)" in txt_unlabeled

    # Labeled matching golden predictions -> 100.00 % for both Accuracy and Golden accuracy
    labeled_samples = [(img, golden.predict_image(img)[0]) for img, _ in unlabeled_samples]
    res_labeled = fpga_link.evaluate(board, labeled_samples, golden_fn=golden)
    txt_labeled = fpga_link.summarize(res_labeled, clock_hz=100_000_000)
    assert "Accuracy:  100.00 %" in txt_labeled
    assert "Golden accuracy: 100.00 %" in txt_labeled


def test_real_ann_evaluate_images_bit_exact():
    golden = fpga_link.load_golden_model("ann")
    board = FakeAnnBoard(golden)

    samples = list(fpga_link.random_images(5, 784, seed=7))
    res = fpga_link.evaluate(board, samples, golden_fn=golden)
    assert res.errors == 0
    assert res.golden_checked == 5
    assert res.golden_matches == 5
    assert res.golden_mismatches == 0
    expected_macs = 784 * 128 + 128 * 10
    assert all(r["activity"] == expected_macs for r in res.rows)
    assert all(r["golden_activity"] == expected_macs for r in res.rows)


def test_golden_catches_class_and_activity_mismatch():
    golden_snn = fpga_link.load_golden_model("snn")
    samples = list(fpga_link.random_images(4, 784, seed=11))

    # Inject a 1-class error on sample index 2
    bad_cls_board = FakeSnnBoard(golden_snn, corrupt_cls_at=2)
    res_cls = fpga_link.evaluate(bad_cls_board, samples, golden_fn=golden_snn)
    assert res_cls.golden_checked == 4
    assert res_cls.golden_matches == 3
    assert res_cls.golden_mismatches == 1
    assert res_cls.rows[2]["golden_match"] == 0
    assert res_cls.rows[2]["predicted"] != res_cls.rows[2]["golden_pred"]

    # Inject a 1-activity error on sample index 1 (even though class matches!)
    bad_act_board = FakeSnnBoard(golden_snn, corrupt_activity_at=1)
    res_act = fpga_link.evaluate(bad_act_board, samples, golden_fn=golden_snn)
    assert res_act.golden_checked == 4
    assert res_act.golden_matches == 3
    assert res_act.golden_mismatches == 1
    assert res_act.rows[1]["golden_match"] == 0
    assert res_act.rows[1]["predicted"] == res_act.rows[1]["golden_pred"]
    assert res_act.rows[1]["activity"] == res_act.rows[1]["golden_activity"] + 1

    # Same check for ANN activity mismatch
    golden_ann = fpga_link.load_golden_model("ann")
    bad_ann_board = FakeAnnBoard(golden_ann, corrupt_activity_at=0)
    res_ann = fpga_link.evaluate(bad_ann_board, samples, golden_fn=golden_ann)
    assert res_ann.golden_mismatches == 1
    assert res_ann.rows[0]["golden_match"] == 0


# ---------------------------------------------------------------------------
# Vector file loading (snn_tiny.json & ann_tiny.json) in image & event modes
# ---------------------------------------------------------------------------
def test_vector_file_snn_tiny_image_and_event_modes():
    vec_path = REPO / "hw" / "src" / "test" / "resources" / "vectors" / "snn_tiny.json"
    doc = json.loads(vec_path.read_text(encoding="utf-8"))
    golden = fpga_link.GoldenModel.from_vector_file(vec_path)
    board = FakeSnnBoard(golden)

    # Image mode (0x01)
    img_samples = list(fpga_link.vector_file_samples(vec_path, mode="image"))
    assert len(img_samples) == len(doc["samples"])
    res_img = fpga_link.evaluate(board, img_samples, golden_fn=golden)
    assert res_img.golden_matches == len(doc["samples"])
    assert res_img.golden_mismatches == 0
    for row, ref in zip(res_img.rows, doc["samples"]):
        assert row["predicted"] == ref["pred"]
        assert row["activity"] == ref["activity"]

    # Event mode (0x02)
    ev_samples = list(fpga_link.vector_file_samples(vec_path, mode="events"))
    assert len(ev_samples) == len(doc["samples"])
    res_ev = fpga_link.evaluate_events(board, ev_samples, golden_fn=golden)
    assert res_ev.golden_matches == len(doc["samples"])
    assert res_ev.golden_mismatches == 0
    for row, ref in zip(res_ev.rows, doc["samples"]):
        assert row["predicted"] == ref["pred"]
        assert row["activity"] == ref["activity"]


def test_vector_file_ann_tiny_image_mode():
    vec_path = REPO / "hw" / "src" / "test" / "resources" / "vectors" / "ann_tiny.json"
    doc = json.loads(vec_path.read_text(encoding="utf-8"))
    golden = fpga_link.GoldenModel.from_vector_file(vec_path)
    board = FakeAnnBoard(golden)

    img_samples = list(fpga_link.vector_file_samples(vec_path, mode="image"))
    res = fpga_link.evaluate(board, img_samples, golden_fn=golden)
    assert res.golden_matches == len(doc["samples"])
    assert res.golden_mismatches == 0
    for row, ref in zip(res.rows, doc["samples"]):
        assert row["predicted"] == ref["pred"]
        assert row["activity"] == ref["activity"]


# ---------------------------------------------------------------------------
# CLI main(...) tests (monkeypatching serial.Serial)
# ---------------------------------------------------------------------------
def test_cli_ping_success_and_failure(monkeypatch, capsys):
    golden = fpga_link.load_golden_model("snn")

    ok_board = FakeSnnBoard(golden)
    _install_fake_serial(monkeypatch, ok_board)
    assert fpga_link.main(["COM5", "ping"]) == 0
    assert "pong" in capsys.readouterr().out

    dead_board = FakeSnnBoard(golden, fail_ping=True)
    _install_fake_serial(monkeypatch, dead_board)
    assert fpga_link.main(["COM5", "ping"]) == 1
    assert "no answer" in capsys.readouterr().out


def test_cli_verify_snn_images_and_events_pass(monkeypatch, capsys, tmp_path):
    golden = fpga_link.load_golden_model("snn")

    # Image mode with random dataset
    board_img = FakeSnnBoard(golden)
    _install_fake_serial(monkeypatch, board_img)
    out_csv = tmp_path / "verify_snn.csv"
    rc = fpga_link.main([
        "COM5", "verify", "--model", "snn", "--dataset", "random",
        "--n", "4", "--seed", "3", "--out", str(out_csv),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Golden:    4/4 bit-exact (0 mismatches)" in out
    assert out_csv.exists()
    assert len(out_csv.read_text().strip().splitlines()) == 5

    # Event mode with random dataset + --mode events
    board_ev = FakeSnnBoard(golden)
    _install_fake_serial(monkeypatch, board_ev)
    rc_ev = fpga_link.main([
        "COM5", "verify", "--model", "snn", "--dataset", "random",
        "--mode", "events", "--n", "3", "--seed", "3",
    ])
    assert rc_ev == 0
    assert "Golden:    3/3 bit-exact (0 mismatches)" in capsys.readouterr().out
    # First write is CMD_PING, next 3 are CMD_EVENTS
    assert board_ev.written[0] == bytes([fpga_link.CMD_PING])
    assert all(w[0] == fpga_link.CMD_EVENTS for w in board_ev.written[1:])


def test_cli_verify_fails_on_ping_or_mismatch(monkeypatch, capsys):
    golden = fpga_link.load_golden_model("snn")

    # Ping failure -> non-zero exit without running inference
    dead = FakeSnnBoard(golden, fail_ping=True)
    _install_fake_serial(monkeypatch, dead)
    assert fpga_link.main(["COM5", "verify", "--model", "snn", "--dataset", "random", "--n", "2"]) == 1
    assert dead.calls == 0
    assert "ping failed" in capsys.readouterr().err

    # 1-class mismatch -> non-zero exit
    bad_cls = FakeSnnBoard(golden, corrupt_cls_at=1)
    _install_fake_serial(monkeypatch, bad_cls)
    assert fpga_link.main([
        "COM5", "verify", "--model", "snn", "--dataset", "random", "--n", "3", "--seed", "5",
    ]) == 1
    captured = capsys.readouterr()
    assert "Golden:    2/3 bit-exact (1 mismatches)" in captured.out
    assert "golden mismatch" in captured.err

    # 1-activity mismatch -> non-zero exit
    bad_act = FakeSnnBoard(golden, corrupt_activity_at=0)
    _install_fake_serial(monkeypatch, bad_act)
    assert fpga_link.main([
        "COM5", "verify", "--model", "snn", "--dataset", "random", "--n", "3", "--seed", "5",
    ]) == 1
    captured = capsys.readouterr()
    assert "Golden:    2/3 bit-exact (1 mismatches)" in captured.out
    assert "golden mismatch" in captured.err


def test_cli_verify_with_tiny_vector_file(monkeypatch, capsys):
    vec_path = REPO / "hw" / "src" / "test" / "resources" / "vectors" / "snn_tiny.json"
    golden_tiny = fpga_link.GoldenModel.from_vector_file(vec_path)

    board = FakeSnnBoard(golden_tiny)
    _install_fake_serial(monkeypatch, board)
    rc = fpga_link.main([
        "COM5", "verify", "--model", "snn", "--vectors", str(vec_path), "--mode", "events",
    ])
    assert rc == 0
    assert "Golden:    4/4 bit-exact (0 mismatches)" in capsys.readouterr().out


def test_cli_eval_with_verify_golden_and_csv_naming(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(fpga_link, "RESULTS", tmp_path)
    golden_ann = fpga_link.load_golden_model("ann")
    board_ann = FakeAnnBoard(golden_ann)
    _install_fake_serial(monkeypatch, board_ann)

    # --model ann without --accel -> CSV named onboard_ann_pynqz2.csv
    rc = fpga_link.main([
        "COM5", "eval", "--dataset", "random", "--n", "3", "--seed", "9",
        "--model", "ann", "--verify-golden", "--board", "pynqz2",
    ])
    assert rc == 0
    expected_csv = tmp_path / "onboard_ann_pynqz2.csv"
    assert expected_csv.exists()
    out = capsys.readouterr().out
    assert "Golden:    3/3 bit-exact (0 mismatches)" in out
    assert "125 MHz" in out

    # --accel snn --verify-golden (model inferred from --accel) -> fails if mismatch injected
    golden_snn = fpga_link.load_golden_model("snn")
    bad_snn = FakeSnnBoard(golden_snn, corrupt_cls_at=0)
    _install_fake_serial(monkeypatch, bad_snn)
    rc_fail = fpga_link.main([
        "COM5", "eval", "--dataset", "random", "--n", "2", "--seed", "1",
        "--accel", "snn", "--verify-golden",
    ])
    assert rc_fail == 1
    assert (tmp_path / "onboard_snn_basys3.csv").exists()


def test_cli_verify_with_custom_same_layer_vector_file(monkeypatch, capsys, tmp_path):
    """Vector file with same [784, 128, 10] layers but custom timesteps/thresholds uses its own params."""
    rng = np.random.default_rng(123)
    w1 = rng.integers(-16, 17, size=(128, 784), dtype=np.int64)
    w2 = rng.integers(-16, 17, size=(10, 128), dtype=np.int64)
    custom_golden = fpga_link.GoldenModel(
        model="snn",
        layers=[784, 128, 10],
        weights=[w1, w2],
        thresholds=[200, 150],
        timesteps=10,  # differs from config/network.json's T=25
        leak_shift=2,
        reset="zero",
        lfsr_seed=0xACE1,
    )
    img_bytes, _ = next(fpga_link.random_images(1, 784, seed=7, density=0.15))
    ev_u16, _ = next(
        fpga_link.random_events(1, 784, timesteps=10, lfsr_seed=0xACE1, seed=7, density=0.15)
    )
    pred, act = custom_golden.predict_events(ev_u16)
    vec_doc = {
        "layers": [784, 128, 10],
        "timesteps": 10,
        "leak_shift": 2,
        "reset": "zero",
        "lfsr_seed": 0xACE1,
        "thresholds": [200, 150],
        "weights_q": [w1.tolist(), w2.tolist()],
        "samples": [
            {
                "label": pred,
                "input_uint8": list(img_bytes),
                "events_u16": [int(e) for e in ev_u16],
                "pred": pred,
                "activity": act,
            }
        ],
    }
    vec_path = tmp_path / "custom_784_T10.json"
    vec_path.write_text(json.dumps(vec_doc), encoding="utf-8")

    # Without --weights-dir: uses vector file's own weights/timesteps/thresholds -> 1/1 bit-exact
    board = FakeSnnBoard(custom_golden)
    _install_fake_serial(monkeypatch, board)
    rc = fpga_link.main([
        "COM5", "verify", "--model", "snn", "--vectors", str(vec_path), "--mode", "events",
    ])
    assert rc == 0
    assert "Golden:    1/1 bit-exact (0 mismatches)" in capsys.readouterr().out

    # With explicit --weights-dir: loads weights/config instead of vector file's weights_q
    real_golden = fpga_link.load_golden_model("snn")
    real_board = FakeSnnBoard(real_golden)
    _install_fake_serial(monkeypatch, real_board)
    rc_override = fpga_link.main([
        "COM5", "verify", "--model", "snn", "--vectors", str(vec_path),
        "--weights-dir", str(REPO / "weights"),
    ])
    assert rc_override == 0
    assert "Golden:    1/1 bit-exact (0 mismatches)" in capsys.readouterr().out


def test_cli_rejects_ann_with_event_datasets(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc1:
        fpga_link.main(["COM5", "eval", "--dataset", "nmnist", "--model", "ann"])
    assert exc1.value.code == 2
    assert "ANN only supports image mode" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc2:
        fpga_link.main(["COM5", "verify", "--dataset", "mnist-events", "--model", "ann"])
    assert exc2.value.code == 2
    assert "ANN only supports image mode" in capsys.readouterr().err


def test_cli_rejects_dummy_expect_with_event_mode(capsys):
    with pytest.raises(SystemExit) as exc:
        fpga_link.main(["COM5", "eval", "--dataset", "nmnist", "--expect", "dummy"])
    assert exc.value.code == 2
    assert "--expect dummy is only supported in image mode" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Dataset helper tests (monkeypatching common.datasets so no torch/tonic needed)
# ---------------------------------------------------------------------------
def test_mnist_and_nmnist_loaders_use_shared_sw_preprocessing(monkeypatch):
    calls = {}
    fake_datasets = types.ModuleType("common.datasets")

    def fake_load_mnist(train, root=None, input_size=28, download=False):
        calls["mnist"] = (train, input_size, download)
        rng = np.random.default_rng(0)
        imgs = rng.integers(0, 64, size=(10, input_size * input_size), dtype=np.uint8)
        labels = np.arange(10, dtype=np.int64)
        return imgs, labels

    def fake_load_nmnist(train, timesteps, root=None, input_size=28, limit=None):
        calls["nmnist"] = (train, timesteps, input_size, limit)
        n_items = 6 if limit is None else min(limit, 6)
        spikes = np.zeros((n_items, timesteps, input_size * input_size), dtype=np.uint8)
        for i in range(n_items):
            spikes[i, i % timesteps, i * 3] = 1
        labels = np.arange(n_items, dtype=np.int64)
        return spikes, labels

    fake_datasets.load_mnist = fake_load_mnist
    fake_datasets.load_nmnist = fake_load_nmnist
    monkeypatch.setitem(sys.modules, "common.datasets", fake_datasets)

    # 16x16 fallback via n_in=256
    imgs_16 = list(fpga_link.mnist_test_images(3, n_in=256))
    assert calls["mnist"] == (False, 16, False)
    assert len(imgs_16) == 3
    assert all(len(img) == 256 for img, _ in imgs_16)

    # Config-driven n_in=None -> 28x28 (784)
    imgs_28 = list(fpga_link.mnist_test_images(4, n_in=None, seed=123))
    assert calls["mnist"] == (False, 28, False)
    assert len(imgs_28) == 4
    assert all(len(img) == 784 for img, _ in imgs_28)

    # mnist_test_events matches rate_encode_lfsr + spikes_to_events
    ev_mnist = list(fpga_link.mnist_test_events(2, n_in=784, timesteps=4, lfsr_seed=0xACE1, seed=123))
    assert len(ev_mnist) == 2
    assert ev_mnist[0][1] == imgs_28[0][1]
    assert ev_mnist[0][0].dtype == np.uint16

    # nmnist_test_events passes limit=n when seed is None and encodes spikes_to_events
    ev_nmnist = list(fpga_link.nmnist_test_events(3, timesteps=5, input_size=28))
    assert calls["nmnist"] == (False, 5, 28, 3)
    assert len(ev_nmnist) == 3
    assert list(ev_nmnist[0][0]) == [(0 << 10) | 0]
    assert list(ev_nmnist[1][0]) == [(1 << 10) | 3]
    assert list(ev_nmnist[2][0]) == [(2 << 10) | 6]

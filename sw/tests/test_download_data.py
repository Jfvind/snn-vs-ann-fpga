"""Tests for the download script's argument handling and the data path logic.

Nothing is downloaded here.
"""

from pathlib import Path

import pytest

from common import paths
from scripts import download_data


def test_default_data_dir_is_sw_data(monkeypatch):
    monkeypatch.delenv("SNN_DATA_DIR", raising=False)
    assert paths.data_dir() == paths.SW_DIR / "data"


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("SNN_DATA_DIR", str(tmp_path))
    assert paths.data_dir() == tmp_path.resolve()


def test_args_default_to_all_datasets(monkeypatch):
    monkeypatch.delenv("SNN_DATA_DIR", raising=False)
    args = download_data.parse_args([])
    assert args.only == ["mnist", "nmnist"]


def test_args_only_and_data_dir(tmp_path):
    args = download_data.parse_args(["--only", "mnist", "--data-dir", str(tmp_path)])
    assert args.only == ["mnist"]
    assert args.data_dir == tmp_path.resolve()


def test_unknown_dataset_rejected():
    with pytest.raises(SystemExit):
        download_data.parse_args(["--only", "cifar"])


def test_failing_download_returns_nonzero(monkeypatch, tmp_path):
    def boom(root: Path):
        raise RuntimeError("mirror down")

    monkeypatch.setitem(download_data.DOWNLOADERS, "mnist", boom)
    assert download_data.main(["--only", "mnist", "--data-dir", str(tmp_path)]) == 1


@pytest.mark.data
def test_mnist_present_if_downloaded():
    """Runs locally after download_data; skipped in CI."""
    torchvision = pytest.importorskip("torchvision")
    root = paths.data_dir()
    if not (root / "MNIST").exists():
        pytest.skip("MNIST not downloaded")
    ds = torchvision.datasets.MNIST(root=root, train=False, download=False)
    assert len(ds) == 10_000

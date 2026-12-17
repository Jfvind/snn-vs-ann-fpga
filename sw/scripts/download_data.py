"""Download the datasets used in the project.

    python -m scripts.download_data                 # MNIST + N-MNIST
    python -m scripts.download_data --only mnist    # just MNIST (~60 MB)
    python -m scripts.download_data --only nmnist   # just N-MNIST (~1 GB)
    python -m scripts.download_data --data-dir D:/datasets

Run from the ``sw/`` folder. Data lands in ``sw/data`` by default
(git-ignored), or in ``$SNN_DATA_DIR`` / ``--data-dir`` if given.
Already-downloaded datasets are detected and skipped.
"""

import argparse
import sys
from pathlib import Path

from common.paths import data_dir

DATASETS = ("mnist", "nmnist")


def download_mnist(root: Path) -> None:
    from torchvision import datasets

    for train in (True, False):
        ds = datasets.MNIST(root=root, train=train, download=True)
        print(f"  MNIST {'train' if train else 'test '}: {len(ds):>6} samples")


def download_nmnist(root: Path) -> None:
    import tonic

    for train in (True, False):
        ds = tonic.datasets.NMNIST(save_to=str(root), train=train)
        print(f"  N-MNIST {'train' if train else 'test '}: {len(ds):>6} samples")


DOWNLOADERS = {"mnist": download_mnist, "nmnist": download_nmnist}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download MNIST and N-MNIST.")
    p.add_argument(
        "--only",
        choices=DATASETS,
        action="append",
        help="Dataset to download (repeatable). Default: all.",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Target folder. Default: $SNN_DATA_DIR or sw/data.",
    )
    args = p.parse_args(argv)
    args.only = args.only or list(DATASETS)
    args.data_dir = (args.data_dir or data_dir()).expanduser().resolve()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data directory: {args.data_dir}")

    failed = []
    for name in args.only:
        print(f"[{name}]")
        try:
            DOWNLOADERS[name](args.data_dir)
        except Exception as exc:  # keep going so one failing mirror doesn't block the rest
            print(f"  FAILED: {exc}", file=sys.stderr)
            failed.append(name)

    if failed:
        print(f"Failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

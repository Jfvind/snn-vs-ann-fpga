"""Shared paths for the Python side of the project.

The dataset folder defaults to ``sw/data`` (git-ignored) and can be moved
with the ``SNN_DATA_DIR`` environment variable.
"""

import os
from pathlib import Path

SW_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SW_DIR.parent


def data_dir() -> Path:
    """Return the dataset root, honouring the SNN_DATA_DIR override."""
    override = os.environ.get("SNN_DATA_DIR")
    return Path(override).expanduser().resolve() if override else SW_DIR / "data"

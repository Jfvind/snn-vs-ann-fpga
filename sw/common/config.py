"""Load and update config/network.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from common.paths import REPO_ROOT

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "network.json"


def load_config(path: Path | None = None) -> Dict[str, Any]:
    """Load network configuration JSON."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: Dict[str, Any], path: Path | None = None) -> Path:
    """Write network configuration JSON with stable formatting."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    return cfg_path


def update_export(
    net: str,
    values: Dict[str, Any],
    path: Path | None = None,
) -> Dict[str, Any]:
    """Update export.<net> in config/network.json and return the full config."""
    if net not in ("ann", "snn"):
        raise ValueError(f"Expected net in ('ann', 'snn'), got {net!r}")
    cfg = load_config(path)
    cfg.setdefault("export", {})[net] = values
    save_config(cfg, path)
    return cfg

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path = "config.yml") -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"empty config file: {path}")
    return cfg


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def ensure_output_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    root = Path(cfg["run"]["output_dir"]) / cfg["run"]["suite_name"]
    dirs = {
        "root": root,
        "raw": root / "raw",
        "figures": root / "figures",
        "tables": root / "tables",
        "logs": root / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    Path("experiment_workspace").mkdir(parents=True, exist_ok=True)
    return dirs


def config_hashable_subset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "workload": cfg.get("workload", {}),
        "solver": cfg.get("solver", {}),
        "experiments": cfg.get("experiments", {}),
        "baselines": cfg.get("baselines", {}),
    }

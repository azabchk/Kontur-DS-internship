from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
RUNS_DIR = ROOT / "runs"


def project_root() -> Path:
    return ROOT


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config_path = config_path.resolve()
    raw = _load_yaml(config_path)
    includes = raw.pop("include", [])
    if not isinstance(includes, list):
        includes = [includes]

    merged: dict[str, Any] = {}
    for include in includes:
        include_path = Path(include)
        if not include_path.is_absolute():
            include_path = (config_path.parent / include_path).resolve()
        merged = deep_merge(merged, load_config(include_path))

    merged = deep_merge(merged, raw)
    merged["_meta"] = {
        "config_path": str(config_path),
        "config_name": config_path.stem,
    }
    return attach_runtime_paths(merged)


def attach_runtime_paths(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    cfg.setdefault("paths", {})
    cfg["paths"].setdefault("root", str(ROOT))
    cfg["paths"].setdefault("data", str(DATA_DIR))
    cfg["paths"].setdefault("runs", str(RUNS_DIR))
    cfg["paths"].setdefault("docs", str(DOCS_DIR))
    cfg["paths"].setdefault("metadata_registry", str(RUNS_DIR / "metadata" / "runs.jsonl"))
    cfg["paths"].setdefault(
        "leaderboard_registry", str(RUNS_DIR / "metadata" / "leaderboard.csv")
    )
    return cfg

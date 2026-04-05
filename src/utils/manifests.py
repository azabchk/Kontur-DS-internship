from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.hash import stable_hash
from src.utils.io import utc_now, write_json


def build_manifest(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    manifest = {
        "kind": kind,
        "created_at": utc_now(),
        "payload": payload,
    }
    manifest["artifact_id"] = f"{kind}-{stable_hash(payload, length=16)}"
    return manifest


def write_manifest(directory: str | Path, name: str, manifest: dict[str, Any]) -> Path:
    return write_json(Path(directory) / f"{name}.json", manifest)

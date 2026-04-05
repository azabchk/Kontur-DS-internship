from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.tracking.registry import create_run_id, run_doctor_or_raise, upsert_run_record
from src.utils.io import ensure_dir, write_json


def run_gkd_cli(args: Any) -> int:
    config = args.config_payload
    run_doctor_or_raise("train", skip_doctor=args.skip_doctor)
    run_id = create_run_id("gkd_scaffold")
    run_dir = ensure_dir(Path(config["paths"]["runs"]) / "reports" / run_id)
    scaffold = {
        "run_id": run_id,
        "status": "planned",
        "kind": "gkd_scaffold",
        "message": (
            "GKD scaffold is wired into the repo, but real execution is intentionally optional. "
            "Use this entrypoint after confirming hardware, TRL version compatibility, and a "
            "validated teacher/student online distillation recipe."
        ),
        "config_snapshot": config,
    }
    write_json(run_dir / "gkd_scaffold.json", scaffold)
    upsert_run_record(
        {
            "run_id": run_id,
            "status": "planned",
            "run_dir": str(run_dir),
            "train_track": "gkd_scaffold",
            "notes": scaffold["message"],
        }
    )
    print(json.dumps(scaffold, indent=2, sort_keys=True))
    return 0

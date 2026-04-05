from __future__ import annotations

import json
from typing import Any

from src.inference.run import infer_run


def build_submission_cli(args: Any) -> int:
    summary = infer_run(run_id=args.run_id, config=args.config_payload, skip_doctor=False)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0

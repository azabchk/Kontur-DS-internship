from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.settings import RUNS_DIR, ROOT
from src.utils.io import ensure_dir, read_json, read_jsonl, slug_now, utc_now, write_json
from src.utils.modeling import check_model_access, get_hf_token, is_package_available

LOGGER = logging.getLogger(__name__)


DOCTOR_DIR = RUNS_DIR / "metadata" / "doctor"
RUNS_REGISTRY = RUNS_DIR / "metadata" / "runs.jsonl"
LEADERBOARD_CSV = RUNS_DIR / "metadata" / "leaderboard.csv"


def load_runs() -> list[dict[str, Any]]:
    return read_jsonl(RUNS_REGISTRY)


def _write_runs(records: list[dict[str, Any]]) -> None:
    ensure_dir(RUNS_REGISTRY.parent)
    with RUNS_REGISTRY.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True))
            handle.write("\n")


def upsert_run_record(record: dict[str, Any]) -> None:
    records = load_runs()
    updated = False
    for index, existing in enumerate(records):
        if existing["run_id"] == record["run_id"]:
            merged = deepcopy(existing)
            merged.update(record)
            records[index] = merged
            updated = True
            break
    if not updated:
        records.append(record)
    _write_runs(records)


def get_run_record(run_id: str) -> dict[str, Any]:
    for record in load_runs():
        if record["run_id"] == run_id:
            return record
    raise FileNotFoundError(f"Run '{run_id}' was not found in {RUNS_REGISTRY}")


def update_run_record(run_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    record = get_run_record(run_id)
    record.update(patch)
    upsert_run_record(record)
    return record


def create_run_id(prefix: str) -> str:
    return f"{slug_now()}_{prefix}"


def _tool_version(path: str | None) -> str | None:
    if not path:
        return None
    return path


def doctor_report(workflow: str = "general") -> dict[str, Any]:
    ensure_dir(DOCTOR_DIR)
    hf_token = get_hf_token()
    python_ok = sys.version_info[:2] == (3, 11)
    uv_path = shutil.which("uv")
    make_path = shutil.which("make")
    kaggle_test_path = ROOT / "data" / "test_public.csv"
    kaggle_submission_path = ROOT / "data" / "sample_submission.csv"
    writable_probe = ensure_dir(RUNS_DIR / "metadata")
    probe_file = writable_probe / ".doctor_write_probe"
    writable = True
    try:
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
    except OSError:
        writable = False

    cuda_available = False
    cuda_detail = "torch not installed"
    if is_package_available("torch"):
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_detail = torch.cuda.get_device_name(0)
        else:
            cuda_detail = "cuda not available"

    gemma_ok, gemma_detail = (False, "HF_TOKEN missing")
    if hf_token:
        gemma_ok, gemma_detail = check_model_access("google/gemma-3-1b-it", hf_token)

    qwen_smoke_ok, qwen_smoke_detail = check_model_access("Qwen/Qwen2.5-0.5B-Instruct", hf_token)
    qwen_real_ok, qwen_real_detail = check_model_access("Qwen/Qwen3-4B-Instruct-2507", hf_token)

    checks = {
        "python_3_11": {"ok": python_ok, "detail": ".".join(map(str, sys.version_info[:3]))},
        "uv": {"ok": bool(uv_path), "detail": _tool_version(uv_path)},
        "make": {"ok": bool(make_path), "detail": _tool_version(make_path)},
        "hf_token": {"ok": bool(hf_token), "detail": "set" if hf_token else "missing"},
        "gemma_access": {"ok": gemma_ok, "detail": gemma_detail},
        "qwen_smoke_access": {"ok": qwen_smoke_ok, "detail": qwen_smoke_detail},
        "qwen_real_access": {"ok": qwen_real_ok, "detail": qwen_real_detail},
        "cuda": {"ok": cuda_available, "detail": cuda_detail},
        "runs_writable": {"ok": writable, "detail": str(writable_probe)},
        "kaggle_test_public": {"ok": kaggle_test_path.exists(), "detail": str(kaggle_test_path)},
        "sample_submission": {
            "ok": kaggle_submission_path.exists(),
            "detail": str(kaggle_submission_path),
        },
    }

    workflow_requirements = {
        "general": ["python_3_11", "uv", "make", "runs_writable"],
        "smoke": ["python_3_11", "uv", "make", "runs_writable"],
        "teacher": ["python_3_11", "uv", "runs_writable", "qwen_real_access"],
        "train": ["python_3_11", "uv", "runs_writable", "gemma_access"],
        "infer": ["python_3_11", "uv", "runs_writable", "gemma_access", "kaggle_test_public"],
    }
    required = workflow_requirements.get(workflow, workflow_requirements["general"])
    ready = all(checks[name]["ok"] for name in required)

    report = {
        "created_at": utc_now(),
        "workflow": workflow,
        "ready": ready,
        "required_checks": required,
        "checks": checks,
    }
    return report


def save_doctor_report(report: dict[str, Any]) -> Path:
    ensure_dir(DOCTOR_DIR)
    path = DOCTOR_DIR / f"doctor_{report['workflow']}_{slug_now()}.json"
    write_json(path, report)
    write_json(DOCTOR_DIR / "latest.json", report)
    write_json(DOCTOR_DIR / f"latest_{report['workflow']}.json", report)
    return path


def run_doctor_or_raise(workflow: str, skip_doctor: bool = False) -> dict[str, Any]:
    if skip_doctor or os.getenv("SKIP_DOCTOR") == "1":
        report = {
            "created_at": utc_now(),
            "workflow": workflow,
            "ready": False,
            "skipped": True,
        }
        save_doctor_report(report)
        return report

    report = doctor_report(workflow=workflow)
    save_doctor_report(report)
    if not report["ready"]:
        raise RuntimeError(
            f"Doctor check failed for workflow '{workflow}'. See {DOCTOR_DIR / 'latest.json'}"
        )
    return report


def doctor_cli(args: Any) -> int:
    report = doctor_report(workflow=args.workflow)
    save_doctor_report(report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if (report["ready"] or not args.strict) else 1


def record_public_score_cli(args: Any) -> int:
    record = update_run_record(
        args.run_id,
        {
            "public_score": float(args.public_score),
            "public_score_recorded_at": utc_now(),
            "notes": args.notes,
        },
    )
    ensure_dir(LEADERBOARD_CSV.parent)
    file_exists = LEADERBOARD_CSV.exists()
    with LEADERBOARD_CSV.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["recorded_at", "run_id", "public_score", "notes"],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "recorded_at": utc_now(),
                "run_id": args.run_id,
                "public_score": float(args.public_score),
                "notes": args.notes,
            }
        )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def promote_run_cli(args: Any) -> int:
    candidate = get_run_record(args.run_id)
    baseline = get_run_record(args.baseline_run_id)
    candidate_local = float(candidate.get("local_eval_mean_accuracy", -1.0))
    baseline_local = float(baseline.get("local_eval_mean_accuracy", -1.0))
    repeat_count = int(candidate.get("local_eval_repeat_count", 0))
    stability_ok = bool(candidate.get("local_eval_stability_ok", False))
    if candidate_local <= baseline_local:
        raise RuntimeError(
            "Promotion blocked: local validation did not improve over the baseline."
        )
    if repeat_count < 2 or not stability_ok:
        raise RuntimeError(
            "Promotion blocked: stable local validation evidence is required. "
            "Public score alone is not enough."
        )
    updated = update_run_record(
        args.run_id,
        {
            "status": "promoted",
            "promotion_reason": args.reason,
            "promoted_at": utc_now(),
            "promoted_over": args.baseline_run_id,
        },
    )
    print(json.dumps(updated, indent=2, sort_keys=True))
    return 0


def package_final_cli(args: Any) -> int:
    run_record = get_run_record(args.run_id)
    run_dir = Path(run_record["run_dir"])
    package_root = ensure_dir(RUNS_DIR / "packages" / f"{slug_now()}_{args.run_id}")
    package_manifest = {
        "run_id": args.run_id,
        "packaged_at": utc_now(),
        "source_run_dir": str(run_dir),
        "copied_paths": [],
    }

    copy_targets = [
        run_dir / "config_snapshot.json",
        run_dir / "run_manifest.json",
        run_dir / "evaluation_summary.json",
        Path(run_record.get("adapter_path", "")),
        Path(run_record.get("submission_path", "")),
        ROOT / "docs" / "method_summary_template.md",
        ROOT / "docs" / "model_card_template.md",
        ROOT / "docs" / "manual_review_checklist.md",
        ROOT / "docs" / "reproducibility.md",
    ]
    for target in copy_targets:
        if not target or not str(target):
            continue
        if not target.exists():
            continue
        destination = package_root / target.name
        if target.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(target, destination)
        else:
            shutil.copy2(target, destination)
        package_manifest["copied_paths"].append(str(destination))

    write_json(package_root / "package_manifest.json", package_manifest)
    print(json.dumps(package_manifest, indent=2, sort_keys=True))
    return 0

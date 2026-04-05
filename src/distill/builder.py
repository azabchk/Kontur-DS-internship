from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.prepare import prepare_data, prepared_dataset_paths
from src.teacher.pipeline import load_teacher_outputs, teacher_artifact_id
from src.utils.hash import stable_hash
from src.utils.io import write_json
from src.utils.manifests import build_manifest
from src.utils.prompts import build_messages


def _bare_expression(text: str) -> str:
    left = text.split("=", 1)[0]
    return left.strip()


def distill_artifact_payload(config: dict[str, Any], mode: str) -> dict[str, Any]:
    prepared = prepared_dataset_paths(config)
    return {
        "mode": mode,
        "dataset_id": prepared["dataset_id"],
        "teacher_artifact_id": teacher_artifact_id(config),
        "student_prompt_variant": config["prompts"]["student_variant"],
        "target_format": config["prompts"]["target_format"],
    }


def distilled_dataset_paths(config: dict[str, Any], mode: str) -> dict[str, Any]:
    payload = distill_artifact_payload(config, mode=mode)
    artifact_id = stable_hash(payload, length=16)
    processed_dir = Path(config["paths"]["data"]) / "processed"
    return {
        "artifact_id": artifact_id,
        "dataset_path": str(processed_dir / f"distill_{mode}_{artifact_id}.parquet"),
        "manifest_path": str(processed_dir / f"distill_{mode}_{artifact_id}.json"),
    }


def build_distilled_dataset(config: dict[str, Any], mode: str) -> dict[str, Any]:
    prepare_data(config)
    teacher_outputs = load_teacher_outputs(config)
    if teacher_outputs.empty:
        raise RuntimeError("Teacher outputs are empty. Run the teacher pipeline first.")

    valid = teacher_outputs.loc[teacher_outputs["competition_valid"] == True].copy()  # noqa: E712
    if mode == "baseline_sft":
        valid = valid.sort_values(["problem_id", "candidate_index", "generated_token_count"])
        valid = valid.groupby("problem_id", as_index=False).head(1)
    elif mode == "rsft":
        limit = int(config["distill"].get("rsft_max_candidates_per_prompt", 4))
        valid = valid.sort_values(["problem_id", "candidate_index", "generated_token_count"])
        valid = valid.groupby("problem_id", as_index=False).head(limit)
    else:
        raise ValueError(f"Unknown distill mode: {mode}")

    rows: list[dict[str, Any]] = []
    for item in valid.to_dict("records"):
        nums = json.loads(item["nums_json"])
        target = int(item["target"])
        assistant_text = _bare_expression(item["normalized_equation"])
        if config["prompts"]["target_format"] == "reason_then_answer":
            assistant_text = item["raw_output"].strip()
        rows.append(
            {
                "example_id": f"{item['problem_id']}__c{item['candidate_index']}",
                "problem_id": item["problem_id"],
                "target": target,
                "nums_json": json.dumps(nums),
                "prompt_messages_json": json.dumps(
                    build_messages(nums=nums, target=target, variant=config["prompts"]["student_variant"])
                ),
                "assistant_text": assistant_text,
                "teacher_model_id": config["teacher"]["model_id"],
                "teacher_candidate_index": int(item["candidate_index"]),
                "distill_mode": mode,
            }
        )

    paths = distilled_dataset_paths(config, mode)
    pd.DataFrame(rows).to_parquet(paths["dataset_path"], index=False)
    manifest = build_manifest(
        kind="distilled_dataset",
        payload={
            **distill_artifact_payload(config, mode=mode),
            "artifact_id": paths["artifact_id"],
            "dataset_path": paths["dataset_path"],
            "row_count": len(rows),
        },
    )
    write_json(paths["manifest_path"], manifest)
    return manifest


def build_sft_dataset_cli(args: Any) -> int:
    manifest = build_distilled_dataset(args.config_payload, mode="baseline_sft")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def build_rsft_dataset_cli(args: Any) -> int:
    manifest = build_distilled_dataset(args.config_payload, mode="rsft")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0

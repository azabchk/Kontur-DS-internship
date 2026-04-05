from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.prepare import prepare_data, prepared_dataset_paths
from src.parsing.equation import extract_equation
from src.tracking.registry import doctor_report, save_doctor_report
from src.utils.hash import stable_hash
from src.utils.io import ensure_dir, write_json
from src.utils.manifests import build_manifest
from src.utils.modeling import (
    check_model_access,
    generate_text_batch,
    get_hf_token,
    infer_model_family,
    load_tokenizer_and_model,
)
from src.utils.prompts import build_messages
from src.verification.countdown import verify_equation

LOGGER = logging.getLogger(__name__)


def _normalize_nums(nums: Any) -> list[int]:
    return [int(value) for value in list(nums)]


def teacher_artifact_payload(config: dict[str, Any]) -> dict[str, Any]:
    dataset_paths = prepared_dataset_paths(config)
    teacher_cfg = config["teacher"]
    prompts_cfg = config["prompts"]
    return {
        "dataset_id": dataset_paths["dataset_id"],
        "source_split": teacher_cfg.get("source_split", "train"),
        "model_id": teacher_cfg["model_id"],
        "prompt_variant": prompts_cfg["teacher_variant"],
        "target_format": prompts_cfg["target_format"],
        "batch_size": teacher_cfg["batch_size"],
        "max_new_tokens": teacher_cfg["max_new_tokens"],
        "temperature": teacher_cfg["temperature"],
        "top_p": teacher_cfg["top_p"],
        "num_return_sequences": teacher_cfg["num_return_sequences"],
        "source_limit": teacher_cfg.get("source_limit"),
    }


def teacher_artifact_id(config: dict[str, Any]) -> str:
    return stable_hash(teacher_artifact_payload(config), length=16)


def teacher_output_dir(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["data"]) / "interim" / "teacher" / teacher_artifact_id(config)


def load_teacher_outputs(config: dict[str, Any]) -> pd.DataFrame:
    output_dir = teacher_output_dir(config)
    parts = sorted(output_dir.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No teacher outputs found in {output_dir}")
    return pd.concat((pd.read_parquet(part) for part in parts), ignore_index=True)


def _load_source_rows(config: dict[str, Any]) -> pd.DataFrame:
    prepared = prepare_data(config)
    source_split = config["teacher"].get("source_split", "train")
    source_path = prepared["train_path"] if source_split == "train" else prepared["validation_path"]
    frame = pd.read_parquet(source_path)
    source_limit = config["teacher"].get("source_limit")
    if source_limit:
        frame = frame.head(int(source_limit)).copy()
    return frame


def _existing_candidate_keys(output_dir: Path) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for part in sorted(output_dir.glob("part-*.parquet")):
        frame = pd.read_parquet(part, columns=["problem_id", "candidate_index"])
        for row in frame.itertuples(index=False):
            keys.add((str(row.problem_id), int(row.candidate_index)))
    return keys


def generate_teacher_outputs(config: dict[str, Any], skip_doctor: bool = False) -> dict[str, Any]:
    general_report = doctor_report(workflow="general")
    save_doctor_report(general_report)
    if not general_report["ready"] and not skip_doctor:
        raise RuntimeError("General doctor checks failed. Run `make doctor` and fix the environment.")

    teacher_cfg = config["teacher"]
    token = get_hf_token()
    access_ok, access_detail = check_model_access(teacher_cfg["model_id"], token)
    if not access_ok:
        raise RuntimeError(f"Teacher model access failed for {teacher_cfg['model_id']}: {access_detail}")

    output_dir = ensure_dir(teacher_output_dir(config))
    frame = _load_source_rows(config)
    existing_keys = _existing_candidate_keys(output_dir)
    num_return_sequences = int(teacher_cfg["num_return_sequences"])

    tokenizer, model, _ = load_tokenizer_and_model(
        model_id=teacher_cfg["model_id"],
        token=token,
        use_4bit=bool(teacher_cfg.get("use_4bit", False)),
        trust_remote_code=bool(teacher_cfg.get("trust_remote_code", False)),
    )

    batch_size = int(teacher_cfg["batch_size"])
    prompt_variant = config["prompts"]["teacher_variant"]
    rows_to_generate = frame.to_dict("records")
    generated_parts: list[Path] = []
    part_index = len(list(output_dir.glob("part-*.parquet")))

    for batch_start in range(0, len(rows_to_generate), batch_size):
        batch_rows = rows_to_generate[batch_start : batch_start + batch_size]
        messages_batch = [
            build_messages(
                nums=_normalize_nums(row["nums"]),
                target=int(row["target"]),
                variant=prompt_variant,
            )
            for row in batch_rows
        ]
        generation_rows = generate_text_batch(
            tokenizer=tokenizer,
            model=model,
            messages_batch=messages_batch,
            generation_config={
                "max_new_tokens": teacher_cfg["max_new_tokens"],
                "do_sample": float(teacher_cfg["temperature"]) > 0.0,
                "temperature": teacher_cfg["temperature"],
                "top_p": teacher_cfg["top_p"],
                "num_return_sequences": num_return_sequences,
            },
        )

        records: list[dict[str, Any]] = []
        for generated in generation_rows:
            source_row = batch_rows[generated["prompt_index"]]
            normalized_nums = _normalize_nums(source_row["nums"])
            key = (str(source_row["problem_id"]), int(generated["candidate_index"]))
            if key in existing_keys:
                continue
            competition_result = verify_equation(
                generated["text"],
                nums=normalized_nums,
                target=int(source_row["target"]),
                policy="competition",
            )
            strict_result = verify_equation(
                generated["text"],
                nums=normalized_nums,
                target=int(source_row["target"]),
                policy="strict_prompt",
            )
            normalization = extract_equation(generated["text"])
            records.append(
                {
                    "problem_id": str(source_row["problem_id"]),
                    "source_row_idx": int(source_row["source_row_idx"]),
                    "target": int(source_row["target"]),
                    "nums_json": json.dumps(normalized_nums),
                    "candidate_index": int(generated["candidate_index"]),
                    "prompt_variant": prompt_variant,
                    "raw_output": generated["text"],
                    "normalized_equation": normalization.equation_text,
                    "competition_valid": bool(competition_result.valid),
                    "competition_failure_code": competition_result.failure_code,
                    "strict_valid": bool(strict_result.valid),
                    "strict_failure_code": strict_result.failure_code,
                    "generated_token_count": int(generated["generated_token_count"]),
                }
            )
            existing_keys.add(key)

        if records:
            part_path = output_dir / f"part-{part_index:05d}.parquet"
            pd.DataFrame(records).to_parquet(part_path, index=False)
            generated_parts.append(part_path)
            part_index += 1
            LOGGER.info("Wrote %s teacher outputs to %s", len(records), part_path)

    outputs = load_teacher_outputs(config)
    manifest = build_manifest(
        kind="teacher_outputs",
        payload={
            **teacher_artifact_payload(config),
            "teacher_artifact_id": teacher_artifact_id(config),
            "output_dir": str(output_dir),
            "row_count": int(len(outputs)),
            "problem_count": int(outputs["problem_id"].nunique()),
            "competition_valid_rate": float(outputs["competition_valid"].mean()) if len(outputs) else 0.0,
            "strict_valid_rate": float(outputs["strict_valid"].mean()) if len(outputs) else 0.0,
            "model_family": infer_model_family(teacher_cfg["model_id"]),
            "tokenizer_family": infer_model_family(teacher_cfg["model_id"]),
            "generated_parts": [str(path) for path in generated_parts],
        },
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def generate_teacher_cli(args: Any) -> int:
    manifest = generate_teacher_outputs(args.config_payload, skip_doctor=args.skip_doctor)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0

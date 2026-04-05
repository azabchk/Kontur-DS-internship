from __future__ import annotations

import ast
import csv
from pathlib import Path
from typing import Any

from src.data.policy import assert_training_source_allowed


def canonical_problem_signature(target: int, nums: list[int]) -> str:
    return f"{target}|{','.join(str(num) for num in sorted(nums))}"


def load_hf_countdown_all_train(
    dataset_name: str,
    config_name: str,
    split_name: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    assert_training_source_allowed("huggingface_countdown_all_train")
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - exercised in runtime only
        raise RuntimeError("datasets is not installed. Run setup with the train extra.") from exc

    dataset = load_dataset(dataset_name, config_name, split=split_name)
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    records: list[dict[str, Any]] = []
    for row_idx, row in enumerate(dataset):
        nums = [int(value) for value in row["nums"]]
        target = int(row["target"])
        records.append(
            {
                "problem_id": f"{config_name}_{split_name}_{row_idx:06d}",
                "source": "huggingface_countdown_all_train",
                "source_row_idx": row_idx,
                "target": target,
                "nums": nums,
                "num_count": len(nums),
                "canonical_signature": canonical_problem_signature(target=target, nums=nums),
                "prompt_messages": row.get("prompt", []),
            }
        )
    return records


def load_local_test_public(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            nums = list(ast.literal_eval(row["nums"]))
            rows.append(
                {
                    "id": str(row["id"]),
                    "target": int(row["target"]),
                    "nums": [int(value) for value in nums],
                    "source": "kaggle_public_test",
                }
            )
    return rows


def load_local_sample_submission(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "id": str(row["id"]),
                    "equation": row["equation"],
                    "source": "sample_submission",
                }
            )
    return rows

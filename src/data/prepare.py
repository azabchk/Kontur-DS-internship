from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.loaders import canonical_problem_signature, load_hf_countdown_all_train
from src.data.policy import NO_TEST_LEAKAGE_POLICY
from src.utils.hash import stable_hash
from src.utils.io import ensure_dir, write_json
from src.utils.manifests import build_manifest

LOGGER = logging.getLogger(__name__)


def _split_assignment(signature: str, split_seed: int, val_fraction: float) -> str:
    bucket_hex = stable_hash({"signature": signature, "seed": split_seed}, length=16)
    bucket_value = int(bucket_hex, 16) / float(16**16 - 1)
    return "validation" if bucket_value < val_fraction else "train"


def _distribution(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def dataset_artifact_payload(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    return {
        "dataset": data_cfg["hf_dataset"],
        "config": data_cfg["hf_config"],
        "split": data_cfg["hf_split"],
        "source_limit": data_cfg.get("source_limit"),
        "val_fraction": data_cfg["val_fraction"],
        "split_seed": data_cfg["split_seed"],
        "frozen_split_name": data_cfg["frozen_split_name"],
    }


def dataset_artifact_id(config: dict[str, Any]) -> str:
    return stable_hash(dataset_artifact_payload(config), length=16)


def prepared_dataset_paths(config: dict[str, Any]) -> dict[str, Any]:
    root_data = Path(config["paths"]["data"])
    processed_dir = root_data / "processed"
    raw_dir = root_data / "raw"
    dataset_id = dataset_artifact_id(config)
    return {
        "dataset_id": dataset_id,
        "raw_path": str(raw_dir / f"countdown_all_{dataset_id}.parquet"),
        "train_path": str(processed_dir / f"train_{dataset_id}.parquet"),
        "validation_path": str(processed_dir / f"validation_{dataset_id}.parquet"),
        "frozen_split_path": str(processed_dir / f"frozen_validation_{dataset_id}.json"),
        "dataset_manifest_path": str(processed_dir / f"prepared_dataset_{dataset_id}.json"),
    }


def prepare_data(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    paths = prepared_dataset_paths(config)
    if Path(paths["dataset_manifest_path"]).exists():
        LOGGER.info("Prepared dataset already exists at %s", paths["dataset_manifest_path"])
        return paths

    root_data = Path(config["paths"]["data"])
    processed_dir = ensure_dir(root_data / "processed")
    raw_dir = ensure_dir(root_data / "raw")

    records = load_hf_countdown_all_train(
        dataset_name=data_cfg["hf_dataset"],
        config_name=data_cfg["hf_config"],
        split_name=data_cfg["hf_split"],
        limit=data_cfg.get("source_limit"),
    )
    frame = pd.DataFrame(records)
    frame["canonical_signature"] = frame.apply(
        lambda row: canonical_problem_signature(int(row["target"]), list(row["nums"])),
        axis=1,
    )
    frame["target_bin"] = (frame["target"] // 100) * 100
    frame["frozen_split"] = frame["canonical_signature"].map(
        lambda value: _split_assignment(
            signature=value,
            split_seed=int(data_cfg["split_seed"]),
            val_fraction=float(data_cfg["val_fraction"]),
        )
    )

    artifact_payload = dataset_artifact_payload(config)
    dataset_id = paths["dataset_id"]

    raw_path = raw_dir / f"countdown_all_{dataset_id}.parquet"
    train_path = processed_dir / f"train_{dataset_id}.parquet"
    val_path = processed_dir / f"validation_{dataset_id}.parquet"
    split_manifest_path = processed_dir / f"frozen_validation_{dataset_id}.json"
    dataset_manifest_path = processed_dir / f"prepared_dataset_{dataset_id}.json"

    frame.to_parquet(raw_path, index=False)
    frame.loc[frame["frozen_split"] == "train"].to_parquet(train_path, index=False)
    frame.loc[frame["frozen_split"] == "validation"].to_parquet(val_path, index=False)

    split_manifest = {
        "split_name": data_cfg["frozen_split_name"],
        "split_seed": int(data_cfg["split_seed"]),
        "val_fraction": float(data_cfg["val_fraction"]),
        "dataset_id": dataset_id,
        "validation_problem_ids": sorted(
            frame.loc[frame["frozen_split"] == "validation", "problem_id"].tolist()
        ),
        "validation_signatures": sorted(
            frame.loc[frame["frozen_split"] == "validation", "canonical_signature"]
            .drop_duplicates()
            .tolist()
        ),
        "summary": {
            "row_count": int(len(frame)),
            "train_rows": int((frame["frozen_split"] == "train").sum()),
            "validation_rows": int((frame["frozen_split"] == "validation").sum()),
            "train_num_count_distribution": _distribution(
                frame.loc[frame["frozen_split"] == "train", "num_count"]
            ),
            "validation_num_count_distribution": _distribution(
                frame.loc[frame["frozen_split"] == "validation", "num_count"]
            ),
            "train_target_bin_distribution": _distribution(
                frame.loc[frame["frozen_split"] == "train", "target_bin"]
            ),
            "validation_target_bin_distribution": _distribution(
                frame.loc[frame["frozen_split"] == "validation", "target_bin"]
            ),
        },
    }
    write_json(split_manifest_path, split_manifest)

    dataset_manifest = build_manifest(
        kind="prepared_dataset",
        payload={
            **artifact_payload,
            "dataset_id": dataset_id,
            "raw_path": str(raw_path),
            "train_path": str(train_path),
            "validation_path": str(val_path),
            "frozen_split_path": str(split_manifest_path),
            "policy": NO_TEST_LEAKAGE_POLICY,
        },
    )
    write_json(dataset_manifest_path, dataset_manifest)

    LOGGER.info(
        "Prepared dataset %s with %s train rows and %s validation rows",
        dataset_id,
        split_manifest["summary"]["train_rows"],
        split_manifest["summary"]["validation_rows"],
    )
    return {
        "dataset_id": dataset_id,
        "raw_path": str(raw_path),
        "train_path": str(train_path),
        "validation_path": str(val_path),
        "frozen_split_path": str(split_manifest_path),
        "dataset_manifest_path": str(dataset_manifest_path),
    }


def prepare_data_cli(args: Any) -> int:
    prepare_data(args.config_payload)
    return 0

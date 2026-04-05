from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.loaders import load_local_test_public
from src.tracking.registry import get_run_record, run_doctor_or_raise, upsert_run_record
from src.utils.io import ensure_dir, slug_now, write_json
from src.utils.modeling import generate_text_batch, get_hf_token, load_tokenizer_and_model
from src.utils.prompts import build_messages
from src.verification.countdown import verify_equation


def choose_prediction(
    candidates: list[dict[str, Any]],
    nums: list[int],
    target: int,
    selection_strategy: str,
) -> dict[str, Any]:
    verified = []
    for candidate in candidates:
        result = verify_equation(candidate["text"], nums=nums, target=target, policy="competition")
        verified.append((candidate, result))

    valid = [(candidate, result) for candidate, result in verified if result.valid]
    if not valid:
        fallback = candidates[0]["text"] if candidates else ""
        return {"prediction_text": fallback, "selection_strategy": selection_strategy}

    if selection_strategy == "first_valid":
        chosen = valid[0][0]["text"]
    elif selection_strategy == "shortest_valid":
        chosen = min(valid, key=lambda item: len(item[1].normalized_equation))[1].normalized_equation
    elif selection_strategy == "majority_valid_expression":
        counter = Counter(result.normalized_equation for _, result in valid)
        best_expression, _ = counter.most_common(1)[0]
        chosen = best_expression
    else:
        raise ValueError(f"Unknown selection strategy: {selection_strategy}")
    return {"prediction_text": chosen, "selection_strategy": selection_strategy}


def _load_student_for_inference(config: dict[str, Any], adapter_path: str):
    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("peft is not installed. Run setup with the train extra.") from exc

    tokenizer, model, _ = load_tokenizer_and_model(
        model_id=config["student"]["model_id"],
        token=get_hf_token(),
        use_4bit=bool(config["train"].get("use_4bit", False)),
        trust_remote_code=bool(config["student"].get("trust_remote_code", False)),
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    return tokenizer, model


def infer_run(run_id: str, config: dict[str, Any], skip_doctor: bool = False) -> dict[str, Any]:
    run_record = get_run_record(run_id)
    run_doctor_or_raise("infer", skip_doctor=skip_doctor)
    test_rows = load_local_test_public(Path(config["paths"]["data"]) / "test_public.csv")
    tokenizer, model = _load_student_for_inference(config, adapter_path=run_record["adapter_path"])

    batch_size = int(config["decode"]["batch_size"])
    rows: list[dict[str, Any]] = []
    exact_matches = 0
    for batch_start in range(0, len(test_rows), batch_size):
        batch = test_rows[batch_start : batch_start + batch_size]
        messages_batch = [
            build_messages(nums=row["nums"], target=row["target"], variant=config["prompts"]["student_variant"])
            for row in batch
        ]
        generated = generate_text_batch(
            tokenizer=tokenizer,
            model=model,
            messages_batch=messages_batch,
            generation_config={
                "max_new_tokens": config["decode"]["max_new_tokens"],
                "do_sample": bool(config["decode"]["do_sample"]),
                "temperature": config["decode"]["temperature"],
                "top_p": config["decode"]["top_p"],
                "num_return_sequences": config["decode"]["n_samples"],
            },
        )
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in generated:
            grouped[int(item["prompt_index"])].append(item)

        for local_index, row in enumerate(batch):
            chosen = choose_prediction(
                candidates=grouped.get(local_index, []),
                nums=row["nums"],
                target=row["target"],
                selection_strategy=config["decode"]["selection_strategy"],
            )
            result = verify_equation(
                chosen["prediction_text"],
                nums=row["nums"],
                target=row["target"],
                policy="competition",
            )
            if result.valid:
                exact_matches += 1
            rows.append(
                {
                    "id": row["id"],
                    "target": row["target"],
                    "nums_json": json.dumps(row["nums"]),
                    "prediction_text": chosen["prediction_text"],
                    "competition_valid": bool(result.valid),
                    "competition_failure_code": result.failure_code,
                }
            )

    slug = slug_now()
    predictions_path = Path(run_record["run_dir"]) / f"inference_predictions_{slug}.parquet"
    submission_path = (
        Path(config["paths"]["runs"]) / "submissions" / f"{run_id}_{config['_meta']['config_name']}_{slug}.csv"
    )
    metadata_path = submission_path.with_suffix(".json")
    ensure_dir(predictions_path.parent)
    ensure_dir(submission_path.parent)
    pd.DataFrame(rows).to_parquet(predictions_path, index=False)
    with submission_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "equation"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "equation": row["prediction_text"]})

    summary = {
        "run_id": run_id,
        "prediction_rows": len(rows),
        "public_exact_accuracy": exact_matches / len(rows) if rows else 0.0,
        "predictions_path": str(predictions_path),
        "submission_path": str(submission_path),
        "metadata_path": str(metadata_path),
    }
    write_json(
        metadata_path,
        {
            **summary,
            "decode_config": config["decode"],
            "input_file": str(Path(config["paths"]["data"]) / "test_public.csv"),
        },
    )
    upsert_run_record(
        {
            **run_record,
            "submission_path": str(submission_path),
            "submission_metadata_path": str(metadata_path),
            "latest_public_exact_accuracy": summary["public_exact_accuracy"],
        }
    )
    return summary


def infer_run_cli(args: Any) -> int:
    summary = infer_run(run_id=args.run_id, config=args.config_payload, skip_doctor=args.skip_doctor)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0

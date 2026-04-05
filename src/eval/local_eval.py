from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.prepare import prepare_data
from src.inference.run import choose_prediction
from src.tracking.registry import get_run_record, run_doctor_or_raise, upsert_run_record
from src.utils.io import ensure_dir, read_json, write_json
from src.utils.modeling import generate_text_batch, get_hf_token, load_tokenizer_and_model
from src.utils.prompts import build_messages
from src.verification.countdown import verify_equation

LOGGER = logging.getLogger(__name__)


def _load_student_with_adapter(config: dict[str, Any], adapter_path: str):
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


def _evaluate_once(run_record: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    prepared = prepare_data(config)
    val_frame = pd.read_parquet(prepared["validation_path"])
    eval_cfg = config["evaluation"]
    if eval_cfg.get("max_examples"):
        val_frame = val_frame.head(int(eval_cfg["max_examples"])).copy()

    tokenizer, model = _load_student_with_adapter(config, adapter_path=run_record["adapter_path"])
    batch_size = int(config["decode"]["batch_size"])
    failure_buckets: Counter[str] = Counter()
    predictions: list[dict[str, Any]] = []
    correct = 0
    strict_correct = 0

    for batch_start in range(0, len(val_frame), batch_size):
        batch_rows = val_frame.iloc[batch_start : batch_start + batch_size].to_dict("records")
        messages_batch = [
            build_messages(
                nums=list(row["nums"]),
                target=int(row["target"]),
                variant=config["prompts"]["student_variant"],
            )
            for row in batch_rows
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

        for local_index, row in enumerate(batch_rows):
            candidates = grouped.get(local_index, [])
            chosen = choose_prediction(
                candidates=candidates,
                nums=list(row["nums"]),
                target=int(row["target"]),
                selection_strategy=config["decode"]["selection_strategy"],
            )
            competition_result = verify_equation(
                chosen["prediction_text"],
                nums=list(row["nums"]),
                target=int(row["target"]),
                policy="competition",
            )
            strict_result = verify_equation(
                chosen["prediction_text"],
                nums=list(row["nums"]),
                target=int(row["target"]),
                policy="strict_prompt",
            )
            if competition_result.valid:
                correct += 1
            else:
                failure_buckets[competition_result.failure_code or "unknown_failure"] += 1
            if strict_result.valid:
                strict_correct += 1

            predictions.append(
                {
                    "problem_id": row["problem_id"],
                    "target": int(row["target"]),
                    "nums_json": json.dumps(list(row["nums"])),
                    "prediction_text": chosen["prediction_text"],
                    "selection_strategy": config["decode"]["selection_strategy"],
                    "competition_valid": bool(competition_result.valid),
                    "competition_failure_code": competition_result.failure_code,
                    "strict_valid": bool(strict_result.valid),
                    "strict_failure_code": strict_result.failure_code,
                }
            )

    total = len(val_frame)
    return {
        "accuracy": correct / total if total else 0.0,
        "strict_accuracy": strict_correct / total if total else 0.0,
        "failure_buckets": dict(failure_buckets),
        "predictions": predictions,
        "total_examples": total,
    }


def evaluate_run(run_id: str, config: dict[str, Any], skip_doctor: bool = False) -> dict[str, Any]:
    run_record = get_run_record(run_id)
    run_doctor_or_raise("infer", skip_doctor=skip_doctor)

    repeat_count = int(config["evaluation"]["repeat_count"])
    repeat_results = [_evaluate_once(run_record=run_record, config=config) for _ in range(repeat_count)]
    accuracies = [result["accuracy"] for result in repeat_results]
    mean_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
    variance = (
        sum((value - mean_accuracy) ** 2 for value in accuracies) / len(accuracies)
        if accuracies
        else 0.0
    )
    std_accuracy = variance ** 0.5
    stability_ok = repeat_count >= 2 and std_accuracy <= float(config["evaluation"]["max_std"])

    summary = {
        "run_id": run_id,
        "repeat_count": repeat_count,
        "accuracies": accuracies,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "stability_ok": stability_ok,
        "strict_accuracy": repeat_results[-1]["strict_accuracy"] if repeat_results else 0.0,
        "failure_buckets": repeat_results[-1]["failure_buckets"] if repeat_results else {},
        "total_examples": repeat_results[-1]["total_examples"] if repeat_results else 0,
    }

    run_dir = ensure_dir(Path(run_record["run_dir"]))
    predictions_path = run_dir / "evaluation_predictions.parquet"
    pd.DataFrame(repeat_results[-1]["predictions"]).to_parquet(predictions_path, index=False)
    write_json(run_dir / "evaluation_summary.json", summary)
    upsert_run_record(
        {
            **run_record,
            "evaluation_summary_path": str(run_dir / "evaluation_summary.json"),
            "local_eval_mean_accuracy": mean_accuracy,
            "local_eval_repeat_count": repeat_count,
            "local_eval_stability_ok": stability_ok,
        }
    )
    return summary


def evaluate_run_cli(args: Any) -> int:
    run_record = get_run_record(args.run_id)
    if args.config:
        from src.settings import load_config

        config = load_config(args.config)
    else:
        config = read_json(run_record["config_snapshot_path"])
    summary = evaluate_run(run_id=args.run_id, config=config, skip_doctor=args.skip_doctor)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0

from __future__ import annotations

import json
import inspect
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.distill.builder import build_distilled_dataset, distilled_dataset_paths
from src.data.prepare import prepared_dataset_paths
from src.eval.local_eval import evaluate_run
from src.tracking.registry import create_run_id, run_doctor_or_raise, upsert_run_record
from src.teacher.pipeline import teacher_artifact_id
from src.utils.io import ensure_dir, write_json
from src.utils.modeling import get_hf_token, load_tokenizer_and_model, render_chat

LOGGER = logging.getLogger(__name__)


def _git_commit_or_default() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "no_commit"
    return result.stdout.strip()


@dataclass
class TrainingExample:
    prompt_messages_json: str
    assistant_text: str


class PromptCompletionDataset:
    def __init__(self, tokenizer: Any, frame: pd.DataFrame, max_seq_length: int) -> None:
        self.tokenizer = tokenizer
        self.rows = frame.to_dict("records")
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        prompt_messages = json.loads(row["prompt_messages_json"])
        prompt_text = render_chat(self.tokenizer, prompt_messages, add_generation_prompt=True)
        full_messages = prompt_messages + [{"role": "assistant", "content": row["assistant_text"]}]
        full_text = render_chat(self.tokenizer, full_messages, add_generation_prompt=False)

        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_length,
        )["input_ids"]
        if self.tokenizer.eos_token_id is not None and (
            not full_ids or full_ids[-1] != self.tokenizer.eos_token_id
        ):
            full_ids.append(self.tokenizer.eos_token_id)
        full_ids = full_ids[: self.max_seq_length]
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        attention_mask = [1] * len(full_ids)
        return {
            "input_ids": full_ids,
            "labels": labels[: len(full_ids)],
            "attention_mask": attention_mask,
        }


class CompletionCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        padded = {"input_ids": [], "labels": [], "attention_mask": []}
        for feature in features:
            pad_length = max_length - len(feature["input_ids"])
            padded["input_ids"].append(
                feature["input_ids"] + [self.tokenizer.pad_token_id] * pad_length
            )
            padded["labels"].append(feature["labels"] + [-100] * pad_length)
            padded["attention_mask"].append(feature["attention_mask"] + [0] * pad_length)
        return {key: torch.tensor(value) for key, value in padded.items()}


def _resolve_distilled_dataset(config: dict[str, Any]) -> dict[str, Any]:
    mode = config["experiment"]["track"]
    if mode not in {"baseline_sft", "rsft"}:
        raise ValueError(f"Unsupported SFT track: {mode}")
    paths = distilled_dataset_paths(config, mode=mode)
    if not Path(paths["dataset_path"]).exists():
        build_distilled_dataset(config, mode=mode)
    return paths


def run_sft(config: dict[str, Any], skip_doctor: bool = False) -> dict[str, Any]:
    doctor_report = run_doctor_or_raise("train", skip_doctor=skip_doctor)
    prepared_paths = prepared_dataset_paths(config)
    from transformers import Trainer, TrainingArguments

    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("peft is not installed. Run setup with the train extra.") from exc

    dataset_paths = _resolve_distilled_dataset(config)
    dataset_frame = pd.read_parquet(dataset_paths["dataset_path"])
    if dataset_frame.empty:
        raise RuntimeError(
            "Distilled dataset is empty. No verified teacher outputs were available for training."
        )
    train_cfg = config["train"]
    run_id = create_run_id(config["_meta"]["config_name"])
    run_dir = ensure_dir(Path(config["paths"]["runs"]) / "reports" / run_id)
    adapter_path = ensure_dir(Path(config["paths"]["runs"]) / "adapters" / run_id)
    checkpoint_dir = ensure_dir(run_dir / "checkpoints")

    config_snapshot_path = run_dir / "config_snapshot.json"
    run_manifest_path = run_dir / "run_manifest.json"
    write_json(config_snapshot_path, config)

    tokenizer, model, quantization_config = load_tokenizer_and_model(
        model_id=config["student"]["model_id"],
        token=get_hf_token(),
        use_4bit=bool(train_cfg.get("use_4bit", False)),
        trust_remote_code=bool(config["student"].get("trust_remote_code", False)),
    )
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=int(train_cfg["lora_r"]),
        lora_alpha=int(train_cfg["lora_alpha"]),
        lora_dropout=float(train_cfg["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(train_cfg["target_modules"]),
    )
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    if bool(train_cfg.get("gradient_checkpointing", False)):
        model.gradient_checkpointing_enable()

    dataset = PromptCompletionDataset(
        tokenizer=tokenizer,
        frame=dataset_frame,
        max_seq_length=int(train_cfg["max_seq_length"]),
    )
    collator = CompletionCollator(tokenizer=tokenizer)

    import torch

    training_args_kwargs = {
        "output_dir": str(checkpoint_dir),
        "per_device_train_batch_size": int(train_cfg["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(train_cfg["gradient_accumulation_steps"]),
        "learning_rate": float(train_cfg["learning_rate"]),
        "weight_decay": float(train_cfg["weight_decay"]),
        "warmup_ratio": float(train_cfg["warmup_ratio"]),
        "lr_scheduler_type": str(train_cfg["lr_scheduler_type"]),
        "num_train_epochs": float(train_cfg["num_train_epochs"]),
        "max_steps": int(train_cfg["max_steps"]),
        "logging_steps": int(train_cfg["logging_steps"]),
        "save_steps": int(train_cfg["save_steps"]),
        "save_total_limit": 2,
        "report_to": [],
        "remove_unused_columns": False,
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "fp16": torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        "dataloader_num_workers": 0,
        "seed": int(config["project"]["seed"]),
        "optim": "paged_adamw_8bit" if quantization_config is not None else "adamw_torch",
    }
    strategy_key = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
        else "evaluation_strategy"
    )
    training_args_kwargs[strategy_key] = "no"

    training_args = TrainingArguments(
        **training_args_kwargs,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=train_cfg.get("resume_from_checkpoint"))
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    run_record = {
        "run_id": run_id,
        "status": "done",
        "run_dir": str(run_dir),
        "adapter_path": str(adapter_path),
        "config_snapshot_path": str(config_snapshot_path),
        "doctor_status": doctor_report,
        "git_commit": _git_commit_or_default(),
        "seed": int(config["project"]["seed"]),
        "dataset_artifact_id": prepared_paths["dataset_id"],
        "frozen_validation_artifact_id": prepared_paths["dataset_id"],
        "teacher_artifact_id": teacher_artifact_id(config),
        "train_track": config["experiment"]["track"],
        "train_target_format": config["prompts"]["target_format"],
        "hyperparameters": train_cfg,
    }
    write_json(run_manifest_path, run_record)
    upsert_run_record(run_record)

    eval_summary = evaluate_run(run_id=run_id, config=config, skip_doctor=True)
    update = {
        "evaluation_summary_path": str(run_dir / "evaluation_summary.json"),
        "local_eval_mean_accuracy": float(eval_summary["mean_accuracy"]),
        "local_eval_repeat_count": int(eval_summary["repeat_count"]),
        "local_eval_stability_ok": bool(eval_summary["stability_ok"]),
        "local_eval_summary": eval_summary,
    }
    run_record.update(update)
    write_json(run_manifest_path, run_record)
    upsert_run_record(run_record)
    return run_record


def run_sft_cli(args: Any) -> int:
    record = run_sft(args.config_payload, skip_doctor=args.skip_doctor)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.prepare import prepare_data_cli
from src.eval.local_eval import evaluate_run_cli
from src.inference.run import infer_run_cli
from src.settings import load_config
from src.submission.build import build_submission_cli
from src.teacher.pipeline import generate_teacher_cli
from src.tracking.registry import (
    doctor_cli,
    package_final_cli,
    promote_run_cli,
    record_public_score_cli,
)
from src.train.gkd import run_gkd_cli
from src.train.sft import run_sft_cli
from src.distill.builder import build_sft_dataset_cli, build_rsft_dataset_cli
from src.utils.logging import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distillation Challenge 2026 CLI")
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor_parser = subparsers.add_parser("doctor", help="Run preflight checks")
    doctor_parser.add_argument("--workflow", default="general")
    doctor_parser.add_argument("--strict", action="store_true")
    doctor_parser.add_argument("--save", action="store_true")
    doctor_parser.set_defaults(func=doctor_cli)

    data_parser = subparsers.add_parser("data", help="Data operations")
    data_subparsers = data_parser.add_subparsers(dest="data_command", required=True)
    data_prepare = data_subparsers.add_parser("prepare")
    data_prepare.add_argument("--config", required=True)
    data_prepare.set_defaults(func=prepare_data_cli)

    teacher_parser = subparsers.add_parser("teacher", help="Teacher generation")
    teacher_subparsers = teacher_parser.add_subparsers(dest="teacher_command", required=True)
    teacher_generate = teacher_subparsers.add_parser("generate")
    teacher_generate.add_argument("--config", required=True)
    teacher_generate.add_argument("--skip-doctor", action="store_true")
    teacher_generate.set_defaults(func=generate_teacher_cli)

    distill_parser = subparsers.add_parser("distill", help="Distilled dataset builders")
    distill_subparsers = distill_parser.add_subparsers(dest="distill_command", required=True)
    distill_sft = distill_subparsers.add_parser("build-sft")
    distill_sft.add_argument("--config", required=True)
    distill_sft.set_defaults(func=build_sft_dataset_cli)
    distill_rsft = distill_subparsers.add_parser("build-rsft")
    distill_rsft.add_argument("--config", required=True)
    distill_rsft.set_defaults(func=build_rsft_dataset_cli)

    train_parser = subparsers.add_parser("train", help="Training entrypoints")
    train_subparsers = train_parser.add_subparsers(dest="train_command", required=True)
    train_sft = train_subparsers.add_parser("sft")
    train_sft.add_argument("--config", required=True)
    train_sft.add_argument("--skip-doctor", action="store_true")
    train_sft.set_defaults(func=run_sft_cli)
    train_gkd = train_subparsers.add_parser("gkd")
    train_gkd.add_argument("--config", required=True)
    train_gkd.add_argument("--skip-doctor", action="store_true")
    train_gkd.set_defaults(func=run_gkd_cli)

    eval_parser = subparsers.add_parser("eval", help="Evaluation")
    eval_subparsers = eval_parser.add_subparsers(dest="eval_command", required=True)
    eval_local = eval_subparsers.add_parser("local")
    eval_local.add_argument("--run-id", required=True)
    eval_local.add_argument("--config")
    eval_local.add_argument("--skip-doctor", action="store_true")
    eval_local.set_defaults(func=evaluate_run_cli)

    infer_parser = subparsers.add_parser("infer", help="Inference")
    infer_subparsers = infer_parser.add_subparsers(dest="infer_command", required=True)
    infer_run = infer_subparsers.add_parser("run")
    infer_run.add_argument("--run-id", required=True)
    infer_run.add_argument("--config", required=True)
    infer_run.add_argument("--skip-doctor", action="store_true")
    infer_run.set_defaults(func=infer_run_cli)

    submit_parser = subparsers.add_parser("submit", help="Submission builders")
    submit_subparsers = submit_parser.add_subparsers(dest="submit_command", required=True)
    submit_build = submit_subparsers.add_parser("build")
    submit_build.add_argument("--run-id", required=True)
    submit_build.add_argument("--config", required=True)
    submit_build.set_defaults(func=build_submission_cli)

    track_parser = subparsers.add_parser("track", help="Run tracking")
    track_subparsers = track_parser.add_subparsers(dest="track_command", required=True)
    track_score = track_subparsers.add_parser("log-score")
    track_score.add_argument("--run-id", required=True)
    track_score.add_argument("--public-score", required=True, type=float)
    track_score.add_argument("--notes", default="")
    track_score.set_defaults(func=record_public_score_cli)
    track_promote = track_subparsers.add_parser("promote")
    track_promote.add_argument("--run-id", required=True)
    track_promote.add_argument("--baseline-run-id", required=True)
    track_promote.add_argument("--reason", default="")
    track_promote.set_defaults(func=promote_run_cli)

    package_parser = subparsers.add_parser("package", help="Final packaging")
    package_subparsers = package_parser.add_subparsers(dest="package_command", required=True)
    package_final = package_subparsers.add_parser("final")
    package_final.add_argument("--run-id", required=True)
    package_final.set_defaults(func=package_final_cli)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.verbose)

    if getattr(args, "config", None):
        args.config = str(Path(args.config))
        args.config_payload = load_config(args.config)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

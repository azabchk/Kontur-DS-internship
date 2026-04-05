# Distillation Challenge 2026 Workspace

Script-first, config-driven, reproducible workspace for the Kaggle competition `distillation-challenge-2026`.

## Principles

- `google/gemma-3-1b-it` is the only student model.
- No training workflow may touch Kaggle test data.
- The frozen validation split is the default truth for early experiments.
- Public leaderboard movement is not enough to promote a run.
- Real training must be portable to stronger hardware without changing code.

## Repo Layout

- `configs/`: composable YAML configs
- `data/`: local inputs plus generated artifacts
- `docs/`: competition, reproducibility, and review notes
- `notebooks/`: diagnostics only
- `runs/`: adapters, submissions, reports, packages, and tracking
- `scripts/`: operator shortcuts
- `src/`: actual implementation
- `tests/`: fast unit and policy tests

## Zero To First Smoke Run

1. Copy `.env.example` to `.env` and set `HF_TOKEN` if you have Gemma access.
2. Run `make setup`
3. Run `make doctor`
4. Run `make smoke`

The smoke path validates:

- environment setup
- verifier tests
- frozen split generation
- dataset manifests
- teacher/train/infer path if Gemma and teacher access are available

## Core Commands

- `make setup`
- `make doctor`
- `make data CONFIG=configs/experiments/smoke_sft_qwen025_05b.yaml`
- `make teacher CONFIG=configs/experiments/smoke_sft_qwen025_05b.yaml`
- `make train-baseline CONFIG=configs/experiments/fast_sft_qwen3_4b_answer_only.yaml`
- `make train-rsft CONFIG=configs/experiments/strong_rsft_qwen3_4b_answer_only.yaml`
- `make eval RUN=<run_id>`
- `make infer RUN=<run_id> CONFIG=configs/experiments/fast_sft_qwen3_4b_answer_only.yaml`
- `make submit RUN=<run_id> CONFIG=configs/experiments/fast_sft_qwen3_4b_answer_only.yaml`
- `make package-final RUN=<run_id>`

## Recommended Day-1 Path

1. Validate the repo with `smoke_sft_qwen025_05b`.
2. Run `fast_sft_qwen3_4b_answer_only` as the first real baseline.
3. Move to `strong_rsft_qwen3_4b_answer_only` as the first serious leaderboard run.
4. Upgrade to `upgrade_rsft_qwen3_8b_answer_only` only after local validation is stable.

## Files To Inspect First

- [README.md](/home/azab-22/Desktop/Kontur%20DS/README.md)
- [configs/experiments/fast_sft_qwen3_4b_answer_only.yaml](/home/azab-22/Desktop/Kontur%20DS/configs/experiments/fast_sft_qwen3_4b_answer_only.yaml)
- [src/verification/countdown.py](/home/azab-22/Desktop/Kontur%20DS/src/verification/countdown.py)

## Notes

- The current machine is treated as a smoke/debug node.
- `doctor` is required by real workflows unless `--skip-doctor` is explicitly passed and logged.
- Submission packaging collects manifests, config snapshots, eval reports, and provenance for manual review.

# Reproducibility

## Environment

- Python: `3.11`
- Dependency manager: `uv`
- Torch installed separately in `scripts/setup_env.sh`

## Required Inputs

- `HF_TOKEN` with Gemma access
- local `data/test_public.csv`
- local `data/sample_submission.csv`

## Frozen Validation

- The main validation split is deterministic and written as a frozen artifact in `data/processed/`.
- Early experiments must reuse the same validation IDs.

## Run Artifacts

Every training run saves:

- config snapshot
- run manifest
- adapter path
- local evaluation summary
- doctor status
- dataset and teacher artifact references

## Rebuild Flow

1. `make setup`
2. `make doctor`
3. `make data CONFIG=<experiment>`
4. `make teacher CONFIG=<experiment>`
5. `make train-baseline CONFIG=<experiment>` or `make train-rsft CONFIG=<experiment>`
6. `make eval RUN=<run_id>`
7. `make submit RUN=<run_id> CONFIG=<experiment>`

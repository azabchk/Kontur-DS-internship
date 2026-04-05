# Competition Notes

## Hard Constraints

- Student is fixed to `google/gemma-3-1b-it`.
- Teacher must be non-Gemma, open, and use a different tokenizer family.
- Teacher must be `<= 8B`.
- No Kaggle test data may be used for training or tuning.
- Public leaderboard is only a weak signal.

## Default Strategy

- Day-1 real baseline: `Qwen/Qwen3-4B-Instruct-2507` teacher, `answer_only` targets.
- Strong early path: RSFT with verified candidates and the frozen validation split.
- Upgrade path: move to `Qwen/Qwen3-8B` only after stable local gains.

## Workspace Policy

- The frozen validation artifact is the default truth for early experiments.
- Promotions require stable local validation improvement.
- Teacher outputs, distilled datasets, training runs, evals, and submissions all store manifests.

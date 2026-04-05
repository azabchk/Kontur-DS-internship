CONFIG ?= configs/experiments/smoke_sft_qwen025_05b.yaml
RUN ?=
BASELINE_RUN ?=
PUBLIC_SCORE ?=
NOTES ?=
REASON ?=

.PHONY: setup doctor smoke data teacher train-baseline train-rsft train-gkd eval infer submit package-final test

setup:
	bash scripts/setup_env.sh

doctor:
	bash scripts/doctor.sh "$(CONFIG)"

smoke:
	bash scripts/smoke_test.sh

data:
	bash scripts/data_prepare.sh "$(CONFIG)"

teacher:
	bash scripts/teacher_generate.sh "$(CONFIG)"

train-baseline:
	bash scripts/train_baseline.sh "$(CONFIG)"

train-rsft:
	bash scripts/train_rsft.sh "$(CONFIG)"

train-gkd:
	bash scripts/train_gkd.sh "$(CONFIG)"

eval:
	bash scripts/eval_local.sh "$(RUN)"

infer:
	bash scripts/infer_submission.sh "$(RUN)" "$(CONFIG)"

submit:
	bash scripts/submit_build.sh "$(RUN)" "$(CONFIG)"

package-final:
	bash scripts/package_final_artifacts.sh "$(RUN)"

test:
	uv run --python 3.11 pytest

from src.data.loaders import canonical_problem_signature
from src.data.prepare import dataset_artifact_id, prepared_dataset_paths, _split_assignment


def test_canonical_signature_is_order_invariant() -> None:
    sig_a = canonical_problem_signature(61, [75, 80, 90, 24])
    sig_b = canonical_problem_signature(61, [24, 90, 80, 75])
    assert sig_a == sig_b


def test_split_assignment_is_deterministic() -> None:
    split_a = _split_assignment("61|24,75,80,90", split_seed=20260402, val_fraction=0.1)
    split_b = _split_assignment("61|24,75,80,90", split_seed=20260402, val_fraction=0.1)
    assert split_a == split_b


def test_prepared_dataset_paths_are_stable() -> None:
    config = {
        "data": {
            "hf_dataset": "HuggingFaceTB/Countdown-Task-GOLD",
            "hf_config": "all",
            "hf_split": "train",
            "source_limit": 64,
            "val_fraction": 0.1,
            "split_seed": 20260402,
            "frozen_split_name": "frozen_main_v1",
        },
        "paths": {"data": "/tmp/example"},
    }
    artifact_a = dataset_artifact_id(config)
    artifact_b = dataset_artifact_id(config)
    assert artifact_a == artifact_b
    assert prepared_dataset_paths(config)["dataset_id"] == artifact_a

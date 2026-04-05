NO_TEST_LEAKAGE_POLICY = (
    "NO TEST LEAKAGE: Kaggle public or private test artifacts must never be used for "
    "training, filtering, pseudo-labeling, prompt tuning, or hyperparameter selection."
)


def assert_training_source_allowed(source_name: str) -> None:
    forbidden = {
        "kaggle_public_test",
        "huggingface_countdown_test",
        "sample_submission",
    }
    if source_name in forbidden:
        raise ValueError(
            f"Forbidden training source '{source_name}'. {NO_TEST_LEAKAGE_POLICY}"
        )

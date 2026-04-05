from src.verification.countdown import verify_equation


def test_valid_subset_usage_competition_policy() -> None:
    result = verify_equation("90 - 80 + 75 - 24", nums=[75, 80, 90, 24], target=61)
    assert result.valid


def test_duplicate_number_usage_is_rejected() -> None:
    result = verify_equation("78 - (67 / 67)", nums=[67, 78], target=77)
    assert not result.valid
    assert result.failure_code == "duplicate_number_usage"


def test_strict_prompt_requires_full_usage() -> None:
    result = verify_equation("50 + 10", nums=[50, 10, 2], target=60, policy="strict_prompt")
    assert not result.valid
    assert result.failure_code == "missing_number_usage"


def test_wrong_result_is_bucketed() -> None:
    result = verify_equation("50 + 2 + 10", nums=[50, 2, 10], target=61)
    assert not result.valid
    assert result.failure_code == "wrong_result"


def test_rhs_mismatch_is_detected() -> None:
    result = verify_equation("50 + 2 + 10 = 61", nums=[50, 2, 10], target=62)
    assert not result.valid
    assert result.failure_code == "rhs_mismatch"

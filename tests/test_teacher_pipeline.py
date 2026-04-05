import json

import numpy as np

from src.teacher.pipeline import _normalize_nums


def test_normalize_nums_converts_numpy_ints_to_builtin_ints() -> None:
    values = np.array([75, 80, 90, 24], dtype=np.int64)
    normalized = _normalize_nums(values)
    assert normalized == [75, 80, 90, 24]
    assert all(isinstance(value, int) for value in normalized)
    assert json.dumps(normalized) == "[75, 80, 90, 24]"

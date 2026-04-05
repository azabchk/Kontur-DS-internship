from pathlib import Path
from types import SimpleNamespace

from src.tracking import registry


def test_promote_requires_local_improvement(monkeypatch, tmp_path) -> None:
    registry_path = tmp_path / "runs.jsonl"
    monkeypatch.setattr(registry, "RUNS_REGISTRY", registry_path)
    monkeypatch.setattr(registry, "LEADERBOARD_CSV", tmp_path / "leaderboard.csv")
    baseline = {
        "run_id": "baseline",
        "local_eval_mean_accuracy": 0.20,
        "local_eval_repeat_count": 2,
        "local_eval_stability_ok": True,
    }
    candidate = {
        "run_id": "candidate",
        "local_eval_mean_accuracy": 0.19,
        "local_eval_repeat_count": 2,
        "local_eval_stability_ok": True,
    }
    registry.upsert_run_record(baseline)
    registry.upsert_run_record(candidate)
    args = SimpleNamespace(run_id="candidate", baseline_run_id="baseline", reason="test")
    try:
        registry.promote_run_cli(args)
    except RuntimeError as exc:
        assert "did not improve" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Promotion should have failed")


def test_record_public_score_updates_run(monkeypatch, tmp_path) -> None:
    registry_path = tmp_path / "runs.jsonl"
    leaderboard_path = tmp_path / "leaderboard.csv"
    monkeypatch.setattr(registry, "RUNS_REGISTRY", registry_path)
    monkeypatch.setattr(registry, "LEADERBOARD_CSV", leaderboard_path)
    registry.upsert_run_record({"run_id": "run-1", "status": "done"})
    args = SimpleNamespace(run_id="run-1", public_score=0.1234, notes="test")
    assert registry.record_public_score_cli(args) == 0
    record = registry.get_run_record("run-1")
    assert record["public_score"] == 0.1234
    assert Path(leaderboard_path).exists()

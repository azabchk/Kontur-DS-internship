from types import SimpleNamespace

from src.tracking import registry


def test_doctor_general_ready_with_minimum_checks(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(registry, "DOCTOR_DIR", tmp_path / "runs" / "metadata" / "doctor")
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test_public.csv").write_text("id,target,nums\n", encoding="utf-8")
    (tmp_path / "data" / "sample_submission.csv").write_text("id,equation\n", encoding="utf-8")
    monkeypatch.setattr(registry, "check_model_access", lambda model_id, token: (False, "offline"))
    report = registry.doctor_report("general")
    assert report["checks"]["runs_writable"]["ok"]
    assert report["ready"]


def test_doctor_train_strict_fails_without_gemma(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(registry, "DOCTOR_DIR", tmp_path / "runs" / "metadata" / "doctor")
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test_public.csv").write_text("id,target,nums\n", encoding="utf-8")
    (tmp_path / "data" / "sample_submission.csv").write_text("id,equation\n", encoding="utf-8")
    monkeypatch.setattr(registry, "check_model_access", lambda model_id, token: (False, "missing"))
    args = SimpleNamespace(workflow="train", strict=True, save=False)
    assert registry.doctor_cli(args) == 1

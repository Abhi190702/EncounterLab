import pytest

from encounterlab.store import read, write
from encounterlab.study import StudyConfig, check_lock, develop, evaluate, files, freeze
from encounterlab.synthetic import generate


def test_workflow(tmp_path, monkeypatch):
    data = tmp_path / "simulation"
    run = tmp_path / "research run"
    generate(data, 2027, "null_history", True)
    cfg = StudyConfig(iterations=3, leaves=(7,), runtime={"threads": 1})
    with pytest.raises(ValueError):
        evaluate(run, data)
    assert develop(data, run, cfg)
    assert not (run / "logs/access.json").exists()
    before = files(run / "development")
    assert develop(data, run, cfg)
    assert files(run / "development") == before
    freeze(run, data)
    for p in (
        run / "feature_manifest.csv",
        run / "effective_config.json",
        run / "development/primary/M2.skops",
        data / "train.json",
    ):
        original = p.read_bytes()
        p.write_bytes(original + b" ")
        if p.name == "effective_config.json":
            write(p, dict(read(p), seed=42))
        with pytest.raises(ValueError):
            check_lock(run, data)
        p.write_bytes(original)
    import encounterlab.study as study

    with monkeypatch.context() as m:
        m.setattr(study, "sources", lambda: {"modified": True})
        with pytest.raises(ValueError):
            evaluate(run, data)
    assert not (run / "logs/access.json").exists()
    with monkeypatch.context() as m:

        def fail(*args):
            raise RuntimeError

        m.setattr(study, "forecast", fail)
        with pytest.raises(RuntimeError):
            evaluate(run, data)
        assert not (run / "completed.json").exists()
    evaluate(run, data)
    hashes = files(run / "evaluation")
    evaluate(run, data)
    assert (
        files(run / "evaluation") == hashes
        and read(run / "stage_status.json")["human_review"] == "pending"
    )
    assert len(read(run / "evaluation/sensitivities.json")) == 19

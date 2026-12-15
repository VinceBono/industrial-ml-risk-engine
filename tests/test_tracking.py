import json

import pytest

from benchmark_plots import save_diagnostics
from dashboard import write_dashboard
from shift_benchmark import run_benchmark
from tracking import log_benchmark


def test_tracking_persists_metrics_and_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    output = tmp_path / "benchmark"
    output.mkdir()
    report = run_benchmark(days=100, vehicles=36)
    (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
    write_dashboard(report, output)
    save_diagnostics(report, output)
    run_id = log_benchmark(report, output)

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path.as_posix()}/mlflow/runs.db")
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["data_source"] == "synthetic"
    assert run.data.params["seed"] == "42"
    assert run.data.params["daily_review_capacity"] == "3"
    assert "cross_dock.xgboost_calibrated.brier" in run.data.metrics
    assert run.data.metrics["cross_dock.xgboost_calibrated.capacity_review_peak_daily_reviews"] == 3
    assert {item.path for item in client.list_artifacts(run_id)} == {
        "report.json",
        "dashboard.html",
        "reliability.png",
        "tree-shap.png",
    }

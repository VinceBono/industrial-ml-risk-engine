"""Record benchmark configurations, measured metrics, and plots in local MLflow."""

import os
import time
from pathlib import Path
from typing import Any


def log_benchmark(report: dict[str, Any], output: Path) -> str:
    """Record one completed synthetic benchmark and return its run identifier."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param
    from mlflow.exceptions import MlflowException

    root = output.resolve().parent / "mlflow"
    root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{(root / 'runs.db').as_posix()}")
    experiment_name = "synthetic-fleet-site-benchmark"
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            client.create_experiment(experiment_name, (root / "artifacts").as_uri())
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError("Local MLflow experiment could not be resolved.")
    scenario = "late-change" if report["late_change"] else "control"
    run = client.create_run(
        experiment.experiment_id, run_name=scenario, tags={"data_source": report["data_source"]}
    )
    run_id = run.info.run_id
    try:
        params = {
            name: report[name]
            for name in (
                "seed",
                "days",
                "vehicles",
                "late_change",
                "validation_review_fraction",
                "daily_review_capacity",
            )
        }
        params.update({f"version.{name}": value for name, value in report["versions"].items()})
        client.log_batch(run_id, params=[Param(key, str(value)) for key, value in params.items()])
        timestamp = int(time.time() * 1000)
        for site in report["sites"]:
            metrics = {f"{site['site']}.prevalence": site["test_prevalence"]}
            for variant, values in site["models"].items():
                prefix = f"{site['site']}.{variant}"
                for name in ("average_precision", "roc_auc", "brier", "ece"):
                    if values[name] is not None:
                        metrics[f"{prefix}.{name}"] = values[name]
                for policy in ("review", "capacity_review"):
                    for name, value in values.get(policy, {}).items():
                        if value is not None:
                            metrics[f"{prefix}.{policy}_{name}"] = value
            client.log_batch(
                run_id, metrics=[Metric(key, value, timestamp, 0) for key, value in metrics.items()]
            )
        for filename in ("report.json", "dashboard.html", "reliability.png", "tree-shap.png"):
            client.log_artifact(run_id, str(output / filename))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id

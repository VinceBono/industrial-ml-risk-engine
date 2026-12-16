"""Benchmark next-day predictions at an unseen site under a future-period shift."""

import argparse
import json
import logging
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from advanced import fit_calibrated_model, log_odds, tree_shap
from dashboard import write_dashboard
from longitudinal import FEATURES, partitions
from monitoring import distribution_shift
from queue_arrivals import evaluate_arrival_replay
from review_queue import daily_queue_mask, summarize_reviews
from shift_simulation import simulate_site_histories

LOGGER = logging.getLogger(__name__)
CALIBRATION_EDGES = np.array([0, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0])


def site_fold(
    frame: pd.DataFrame, held_out_site: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reserve future rows from one site and exclude that site from both fits."""
    train, calibration, future = partitions(frame)
    fold = (
        train.loc[train.site != held_out_site],
        calibration.loc[calibration.site != held_out_site],
        future.loc[future.site == held_out_site],
    )
    if any(part.empty for part in fold):
        raise ValueError(f"Site {held_out_site!r} has an empty train, calibration, or test split.")
    return fold


def reliability_bins(y: np.ndarray, probability: np.ndarray) -> list[dict[str, float | int]]:
    """Use common probability intervals so reliability curves are comparable across sites."""
    bin_index = np.searchsorted(CALIBRATION_EDGES[1:-1], probability, side="right")
    bins = []
    for index, (left, right) in enumerate(zip(CALIBRATION_EDGES, CALIBRATION_EDGES[1:])):
        members = bin_index == index
        if members.any():
            bins.append(
                {
                    "left": float(left),
                    "right": float(right),
                    "rows": int(members.sum()),
                    "mean_probability": float(probability[members].mean()),
                    "observed_rate": float(y[members].mean()),
                }
            )
    return bins


def probability_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    """Summarize discrimination, probability error, and binned reliability."""
    both_classes = np.unique(y).size == 2
    bins = reliability_bins(y, probability)
    return {
        "average_precision": float(average_precision_score(y, probability))
        if both_classes
        else None,
        "roc_auc": float(roc_auc_score(y, probability)) if both_classes else None,
        "brier": float(brier_score_loss(y, probability)),
        "mean_probability": float(probability.mean()),
        "ece": sum(
            cell["rows"] * abs(cell["mean_probability"] - cell["observed_rate"]) for cell in bins
        )
        / len(y),
        "reliability": bins,
    }


def review_metrics(
    y: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    fraction: float,
    *,
    days: np.ndarray | None = None,
) -> dict[str, int | float | None]:
    """Set the review threshold on validation, then measure actual load on test."""
    threshold = float(np.quantile(calibration, 1 - fraction, method="higher"))
    # Ties and site drift can change the realized review rate substantially.
    return {"threshold": threshold, **summarize_reviews(y, test >= threshold, days)}


def paired_brier_delta(
    vehicles: np.ndarray, y: np.ndarray, raw: np.ndarray, calibrated: np.ndarray, seed: int
) -> dict[str, float | list[float] | None]:
    """Estimate conditional test-set uncertainty by resampling entire vehicle histories."""
    error_delta = (calibrated - y) ** 2 - (raw - y) ** 2
    groups = pd.DataFrame({"vehicle": vehicles, "delta": error_delta}).groupby("vehicle")
    totals = groups.delta.agg(["sum", "size"]).to_numpy()
    if len(totals) < 2:
        return {"delta": float(error_delta.mean()), "ci_95": None}
    # Rows from the same vehicle share workload and rolling features. A row bootstrap
    # would treat those dependent rows as independent and can understate uncertainty.
    draw = np.random.default_rng(seed).integers(len(totals), size=(1000, len(totals)))
    sampled_totals = totals[draw].sum(axis=1)
    interval = np.quantile(sampled_totals[:, 0] / sampled_totals[:, 1], [0.025, 0.975])
    return {"delta": float(error_delta.mean()), "ci_95": interval.tolist()}


def describe_partition(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "first_day": int(frame.day.min()),
        "last_day": int(frame.day.max()),
        "rows": len(frame),
        "vehicles": int(frame.vehicle.nunique()),
        "events": int(frame.target.sum()),
    }


def evaluate_fold(
    frame: pd.DataFrame,
    site: str,
    *,
    seed: int,
    review_fraction: float,
    daily_review_capacity: int = 3,
    replay_late_scores: bool = False,
) -> dict[str, Any]:
    train, validation, test = site_fold(frame, site)
    xgb_model, calibrator = fit_calibrated_model(train, validation, seed=seed)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(train[FEATURES], train.target)
    validation_raw = xgb_model.predict_proba(validation[FEATURES])[:, 1]
    validation_calibrated = calibrator.predict_proba(log_odds(validation_raw))[:, 1]
    raw = xgb_model.predict_proba(test[FEATURES])[:, 1]
    calibrated = calibrator.predict_proba(log_odds(raw))[:, 1]
    scores = {
        "logistic": (
            logistic.predict_proba(validation[FEATURES])[:, 1],
            logistic.predict_proba(test[FEATURES])[:, 1],
        ),
        "xgboost_raw": (validation_raw, raw),
        "xgboost_calibrated": (validation_calibrated, calibrated),
    }
    y = test.target.to_numpy()
    test_days = test.day.to_numpy()
    metrics = {"training_rate": probability_metrics(y, np.full(len(y), train.target.mean()))}
    for name, (validation_scores, test_scores) in scores.items():
        metrics[name] = probability_metrics(y, test_scores)
        metrics[name]["review"] = review_metrics(
            y, validation_scores, test_scores, review_fraction, days=test_days
        )
        selected = daily_queue_mask(test, test_scores, daily_review_capacity)
        metrics[name]["capacity_review"] = summarize_reviews(y, selected, test_days)

    sample = test[FEATURES].sample(n=min(len(test), 300), random_state=seed)
    shap = np.abs(tree_shap(xgb_model, sample)).mean(axis=0)
    report = {
        "site": site,
        "training": describe_partition(train),
        "calibration": describe_partition(validation),
        "test": describe_partition(test),
        "test_prevalence": float(y.mean()),
        "feature_means": {
            "training": train[FEATURES].mean().to_dict(),
            "test": test[FEATURES].mean().to_dict(),
        },
        "models": metrics,
        "drift": {
            "features": {
                name: distribution_shift(train[name].to_numpy(), test[name].to_numpy())
                for name in FEATURES
            },
            "calibrated_probability": distribution_shift(validation_calibrated, calibrated),
        },
        "calibrated_minus_raw_brier": paired_brier_delta(
            test.vehicle.to_numpy(), y, raw, calibrated, seed
        ),
        "shap_sample_rows": len(sample),
        "mean_absolute_shap_raw_margin": dict(zip(FEATURES, shap.astype(float).tolist())),
    }
    if replay_late_scores:
        report["arrival_replay"] = evaluate_arrival_replay(
            test,
            {name: scores[name][1] for name in ("logistic", "xgboost_calibrated")},
            daily_review_capacity,
            seed,
        )
    return report


def run_benchmark(
    *,
    days: int = 180,
    vehicles: int = 180,
    seed: int = 42,
    late_change: bool = True,
    review_fraction: float = 0.10,
    daily_review_capacity: int = 3,
    replay_late_scores: bool = False,
) -> dict[str, Any]:
    """Evaluate fixed model specifications on every held-out site and report provenance."""
    if not 0 < review_fraction < 1:
        raise ValueError("Review fraction must be between 0 and 1.")
    if daily_review_capacity < 0:
        raise ValueError("Daily review capacity must be nonnegative.")
    frame = simulate_site_histories(
        days=days, vehicles=vehicles, seed=seed, late_change=late_change
    )
    return {
        "schema_version": 1,
        "data_source": "synthetic",
        "seed": seed,
        "days": days,
        "vehicles": vehicles,
        "late_change": late_change,
        "validation_review_fraction": review_fraction,
        "daily_review_capacity": daily_review_capacity,
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "xgboost": xgb.__version__,
        },
        "sites": [
            evaluate_fold(
                frame,
                site,
                seed=seed,
                review_fraction=review_fraction,
                daily_review_capacity=daily_review_capacity,
                replay_late_scores=replay_late_scores,
            )
            for site in sorted(frame.site.unique())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--vehicles", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-fraction", type=float, default=0.1)
    parser.add_argument(
        "--daily-review-capacity",
        type=int,
        default=3,
        help="Maximum vehicle records per site per day for the fixed-capacity policy.",
    )
    parser.add_argument("--no-late-change", action="store_true")
    parser.add_argument(
        "--replay-late-scores",
        action="store_true",
        help="Measure how score delivery delays affect the fixed-capacity review queue.",
    )
    parser.add_argument(
        "--mlflow", action="store_true", help="Track the run in a local SQLite store."
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/site-benchmark"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        report = run_benchmark(
            days=args.days,
            vehicles=args.vehicles,
            seed=args.seed,
            late_change=not args.no_late_change,
            review_fraction=args.review_fraction,
            daily_review_capacity=args.daily_review_capacity,
            replay_late_scores=args.replay_late_scores,
        )
    except ValueError as error:
        parser.error(str(error))

    from benchmark_plots import save_diagnostics

    args.output.mkdir(parents=True, exist_ok=True)
    save_diagnostics(report, args.output)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_dashboard(report, args.output)
    if args.mlflow:
        from tracking import log_benchmark

        try:
            run_id = log_benchmark(report, args.output)
        except ModuleNotFoundError as error:
            if error.name != "mlflow":
                raise
            parser.error("Install requirements-tracking.txt to enable MLflow.")
        LOGGER.info("mlflow_run_id=%s", run_id)
    for site in report["sites"]:
        LOGGER.info(
            "site=%s events=%d rows=%d", site["site"], site["test"]["events"], site["test"]["rows"]
        )
    LOGGER.info("output=%s", args.output)


if __name__ == "__main__":
    main()

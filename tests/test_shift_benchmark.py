import numpy as np
import pandas as pd

from longitudinal import FEATURES
from shift_benchmark import paired_brier_delta, probability_metrics, run_benchmark, site_fold
from shift_simulation import SITE_PROFILES, simulate_site_histories


def test_late_change_preserves_prior_telemetry_and_labels():
    days = 96
    shifted = simulate_site_histories(days=days, vehicles=24)
    control = simulate_site_histories(days=days, vehicles=24, late_change=False)
    future_start = int(0.8 * (days - 1))
    pd.testing.assert_frame_equal(
        shifted[shifted.day < future_start], control[control.day < future_start]
    )
    cross_dock = (shifted.site == "cross_dock") & (shifted.day > future_start)
    assert shifted.loc[cross_dock, "hours_7d"].mean() > control.loc[cross_dock, "hours_7d"].mean()
    assert shifted.day.min() == 6
    assert shifted.day.max() == days - 2
    assert shifted[FEATURES].notna().all().all()


def test_site_fold_excludes_test_vehicles_and_embargoes_labels():
    frame = simulate_site_histories(days=96, vehicles=24)
    train, calibration, test = site_fold(frame, "yard")
    assert "yard" not in set(train.site) | set(calibration.site)
    assert set(test.site) == {"yard"}
    assert set(test.vehicle).isdisjoint(set(train.vehicle) | set(calibration.vehicle))
    assert train.day.max() + 1 < calibration.day.min()
    assert calibration.day.max() + 1 < test.day.min()


def test_calibration_edges_and_one_class_site():
    stats = probability_metrics(np.zeros(4), np.array([0.0, 0.025, 0.9, 1.0]))
    assert stats["average_precision"] is None
    assert stats["roc_auc"] is None
    assert [item["rows"] for item in stats["reliability"]] == [1, 1, 2]
    assert np.isclose(stats["ece"], np.mean([0.0, 0.025, 0.9, 1.0]))


def test_paired_delta_preserves_cluster_sizes():
    result = paired_brier_delta(
        np.array([0, 0, 1]),
        np.array([0, 0, 0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        seed=42,
    )
    assert result["delta"] == 2 / 3
    assert result["ci_95"] == [0.0, 1.0]


def test_all_sites_produce_diagnostics_on_held_out_rows():
    report = run_benchmark(days=100, vehicles=36)
    assert {fold["site"] for fold in report["sites"]} == set(SITE_PROFILES)
    for fold in report["sites"]:
        assert set(fold["mean_absolute_shap_raw_margin"]) == set(FEATURES)
        assert set(fold["models"]) == {
            "training_rate",
            "logistic",
            "xgboost_raw",
            "xgboost_calibrated",
        }
        assert (
            sum(cell["rows"] for cell in fold["models"]["xgboost_raw"]["reliability"])
            == (fold["test"]["rows"])
        )
        assert 0 <= fold["models"]["xgboost_calibrated"]["review"]["review_rate"] <= 1
        capped = fold["models"]["xgboost_calibrated"]["capacity_review"]
        assert capped["peak_daily_reviews"] == report["daily_review_capacity"]

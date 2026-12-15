"""Synthetic industrial risk demonstration; not a validated safety system."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["motion_hours_7d", "impacts_7d", "night_shift", "vehicle_age_years"]
TARGET = "high_impact_next_24h"


def generate(n=12000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="h"),
            "motion_hours_7d": rng.uniform(0, 56, n),
            "impacts_7d": rng.poisson(1.2, n),
            "night_shift": rng.integers(0, 2, n),
            "vehicle_age_years": rng.uniform(0, 15, n),
        }
    )
    logit = (
        -5
        + 0.035 * df.motion_hours_7d
        + 0.65 * df.impacts_7d
        + 0.4 * df.night_shift
        + 0.05 * df.vehicle_age_years
    )
    df[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df


def split(df):
    df = df.sort_values("timestamp")
    boundary = df.timestamp.iloc[int(len(df) * 0.8)]
    return df[df.timestamp < boundary - pd.Timedelta(hours=24)], df[df.timestamp >= boundary]


def train(output="artifacts"):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    train_df, test_df = split(generate())
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=20, random_state=42, n_jobs=2
        ),
    }
    results = {
        "test_prevalence": float(test_df[TARGET].mean()),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "models": {},
    }
    for name, model in models.items():
        model.fit(train_df[FEATURES], train_df[TARGET])
        p = model.predict_proba(test_df[FEATURES])[:, 1]
        results["models"][name] = {
            "average_precision": float(average_precision_score(test_df[TARGET], p)),
            "roc_auc": float(roc_auc_score(test_df[TARGET], p)),
            "f1_at_0.5": float(f1_score(test_df[TARGET], p >= 0.5, zero_division=0)),
        }
        joblib.dump(model, out / f"{name}.joblib")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts")
    print(json.dumps(train(parser.parse_args().output), indent=2))

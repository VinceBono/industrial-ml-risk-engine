"""Simulated fleet histories and leakage-aware risk evaluation."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["hours_7d", "impacts_7d", "age", "temperature"]


def simulate(days=180, vehicles=120, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for vehicle in range(vehicles):
        age = rng.uniform(0, 15)
        hours = rng.uniform(0, 12, days)
        temp = 40 + age + rng.normal(0, 5, days)
        impacts = rng.poisson(0.05 + hours * 0.025)
        probability = 1 / (1 + np.exp(-(-4 + 0.08 * hours + 0.12 * (temp - 40) + 0.5 * impacts)))
        severe = rng.binomial(1, probability)
        frame = pd.DataFrame(
            {
                "vehicle": vehicle,
                "site": vehicle % 6,
                "day": np.arange(days),
                "age": age,
                "temperature": temp,
                "hours_7d": pd.Series(hours).rolling(7).sum(),
                "impacts_7d": pd.Series(impacts).rolling(7).sum(),
                "target": pd.Series(severe).shift(-1),
            }
        )
        rows.append(frame.dropna())
    return pd.concat(rows, ignore_index=True)


def partitions(df):
    end = int(df.day.max()) + 1
    a, b = int(end * 0.6), int(end * 0.8)
    return df[df.day < a - 1], df[(df.day >= a) & (df.day < b - 1)], df[df.day >= b]


def evaluate():
    train, val, test = partitions(simulate())
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boosting": HistGradientBoostingClassifier(
            max_iter=100, l2_regularization=1, random_state=42
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.target)
        p = model.predict_proba(val[FEATURES])[:, 1]
        precision, recall, thresholds = precision_recall_curve(val.target, p)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        threshold = float(thresholds[np.argmax(f1)])
        p = model.predict_proba(test[FEATURES])[:, 1]
        results[name] = {
            "threshold": threshold,
            "average_precision": average_precision_score(test.target, p),
            "roc_auc": roc_auc_score(test.target, p),
            "f1": f1_score(test.target, p >= threshold),
            "brier": brier_score_loss(test.target, p),
            "prevalence": float(test.target.mean()),
        }
    return results


if __name__ == "__main__":
    import json

    print(json.dumps(evaluate(), indent=2))

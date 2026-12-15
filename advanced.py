"""Train XGBoost and calibrate probabilities on a separate chronological partition."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from longitudinal import FEATURES, partitions, simulate


def log_odds(probability: np.ndarray) -> np.ndarray:
    """Clip probabilities before taking logits to avoid infinite values."""
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrated_model(
    train: pd.DataFrame, validation: pd.DataFrame, *, seed: int = 42
) -> tuple[XGBClassifier, LogisticRegression]:
    """Fit the classifier on history and the calibrator on validation only."""
    if any(part.target.nunique() != 2 for part in (train, validation)):
        raise ValueError("Training and calibration each need both target classes.")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=seed,
        n_jobs=2,
        eval_metric="logloss",
    )
    model.fit(train[FEATURES], train.target)
    calibrator = LogisticRegression()
    calibrator.fit(log_odds(model.predict_proba(validation[FEATURES])[:, 1]), validation.target)
    return model, calibrator


def tree_shap(model: XGBClassifier, features: pd.DataFrame) -> np.ndarray:
    """Return per-feature contributions in raw log-odds after checking additivity."""
    contributions = model.get_booster().predict(xgb.DMatrix(features), pred_contribs=True)
    margins = model.predict(features, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), margins, atol=1e-4)
    return contributions[:, :-1]


def fit_models() -> tuple[XGBClassifier, LogisticRegression, pd.DataFrame]:
    """Fit the historical experiment and return the held-out future rows."""
    train, validation, test = partitions(simulate())
    model, calibrator = fit_calibrated_model(train, validation)
    return model, calibrator, test


def evaluate() -> dict:
    model, calibrator, test = fit_models()
    raw = model.predict_proba(test[FEATURES])[:, 1]
    calibrated = calibrator.predict_proba(log_odds(raw))[:, 1]
    # Native TreeSHAP contributions are in raw log-odds, not calibrated probability.
    sample = test[FEATURES].iloc[:100]
    contributions = tree_shap(model, sample)
    return {
        "prevalence": float(test.target.mean()),
        "raw_brier": float(brier_score_loss(test.target, raw)),
        "calibrated_brier": float(brier_score_loss(test.target, calibrated)),
        "average_precision": float(average_precision_score(test.target, calibrated)),
        "roc_auc": float(roc_auc_score(test.target, calibrated)),
        "mean_absolute_shap": dict(
            zip(FEATURES, np.abs(contributions).mean(axis=0).astype(float).tolist())
        ),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))

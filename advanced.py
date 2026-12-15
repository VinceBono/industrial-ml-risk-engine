"""Train XGBoost and calibrate probabilities on a separate chronological partition."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier
from longitudinal import FEATURES, simulate, partitions


def log_odds(probability: np.ndarray) -> np.ndarray:
    """Clip probabilities before taking logits to avoid infinite values."""
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_models():
    """Fit the tree model on history and the calibrator on validation only."""
    train, validation, test = partitions(simulate())
    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                          random_state=42, n_jobs=2, eval_metric="logloss")
    model.fit(train[FEATURES], train.target)
    calibrator = LogisticRegression()
    calibrator.fit(log_odds(model.predict_proba(validation[FEATURES])[:, 1]),
                   validation.target)
    return model, calibrator, test


def evaluate() -> dict:
    model, calibrator, test = fit_models()
    raw = model.predict_proba(test[FEATURES])[:, 1]
    calibrated = calibrator.predict_proba(log_odds(raw))[:, 1]
    # Native TreeSHAP contributions are in raw log-odds, not calibrated probability.
    import xgboost as xgb
    sample = test[FEATURES].iloc[:100]
    contributions = model.get_booster().predict(xgb.DMatrix(sample), pred_contribs=True)
    margins = model.predict(sample, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), margins, atol=1e-4)
    return {"prevalence": float(test.target.mean()),
            "raw_brier": float(brier_score_loss(test.target, raw)),
            "calibrated_brier": float(brier_score_loss(test.target, calibrated)),
            "average_precision": float(average_precision_score(test.target, calibrated)),
            "roc_auc": float(roc_auc_score(test.target, calibrated)),
            "mean_absolute_shap": dict(zip(FEATURES, np.abs(contributions[:, :-1]).mean(axis=0).astype(float).tolist()))}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))

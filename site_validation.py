"""Evaluate generalization to unseen simulated sites and future days."""

import json

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from longitudinal import FEATURES, simulate


def split_site_time(frame, held_out_site: int):
    """Keep the held-out site out of fitting and reserve future days for testing."""
    boundary = int((frame.day.max() + 1) * 0.8)
    # A one-day gap prevents training labels from crossing the forecast boundary.
    train = frame[(frame.site != held_out_site) & (frame.day < boundary - 1)]
    test = frame[(frame.site == held_out_site) & (frame.day >= boundary)]
    if train.empty or test.empty:
        raise ValueError("Both training and test partitions must contain observations.")
    return train, test


def evaluate_sites() -> list[dict]:
    """Report each site's results separately rather than hiding weak sites in an average."""
    frame = simulate()
    results = []
    for site in sorted(frame.site.unique()):
        train, test = split_site_time(frame, site)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[FEATURES], train.target)
        probability = model.predict_proba(test[FEATURES])[:, 1]
        # A constant probability estimated on training data is a useful reference.
        reference = [float(train.target.mean())] * len(test)
        results.append(
            {
                "site": int(site),
                "test_rows": len(test),
                "prevalence": float(test.target.mean()),
                "average_precision": float(average_precision_score(test.target, probability)),
                "roc_auc": float(roc_auc_score(test.target, probability))
                if test.target.nunique() == 2
                else None,
                "brier": float(brier_score_loss(test.target, probability)),
                "reference_brier": float(brier_score_loss(test.target, reference)),
            }
        )
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate_sites(), indent=2))

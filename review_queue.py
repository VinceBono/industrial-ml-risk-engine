"""Review policies for a held-out site's synthetic vehicle-day scores."""

import numpy as np
import pandas as pd


def daily_queue_mask(frame: pd.DataFrame, scores: np.ndarray, capacity: int) -> np.ndarray:
    """Select up to capacity records from each day of one site in input row order."""
    if capacity < 0:
        raise ValueError("Daily review capacity must be nonnegative.")
    ranked = frame[["day", "vehicle"]].reset_index(drop=True).assign(score=scores)
    # Vary the reproducible tie break by day so equal scores do not always favor
    # the same vehicle. Labels and other days' scores are absent from the ranking.
    ranked["tie_break"] = pd.util.hash_pandas_object(ranked[["day", "vehicle"]], index=False)
    ranked = ranked.sort_values(
        ["day", "score", "tie_break", "vehicle"], ascending=[True, False, True, True]
    )
    selected = np.zeros(len(frame), dtype=bool)
    selected[ranked.groupby("day", sort=False).head(capacity).index] = True
    return selected


def summarize_reviews(
    y: np.ndarray, selected: np.ndarray, days: np.ndarray | None = None
) -> dict[str, int | float | None]:
    """Measure workload and event capture after a review policy has selected rows."""
    daily_counts = pd.Series(selected).groupby(days).sum() if days is not None else None
    return {
        "reviewed": int(selected.sum()),
        "events_captured": int(y[selected].sum()),
        "review_rate": float(selected.mean()),
        "precision": float(y[selected].mean()) if selected.any() else None,
        "recall": float(selected[y == 1].mean()) if y.any() else None,
        "peak_daily_reviews": int(daily_counts.max()) if daily_counts is not None else None,
    }

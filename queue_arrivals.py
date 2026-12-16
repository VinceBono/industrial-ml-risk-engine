"""Replay a fixed review budget with simulated late model-score delivery."""

import numpy as np
import pandas as pd

from review_queue import daily_queue_mask

BASE_DELAY_PROBABILITIES = (0.8, 0.15, 0.05)


def replay_review_days(
    frame: pd.DataFrame,
    scores: np.ndarray,
    arrival_days: np.ndarray,
    capacity: int,
    *,
    max_age: int = 0,
    fresh_first: bool = False,
) -> np.ndarray:
    """Schedule at most capacity rows per day, once each, using only arrived scores."""
    days = frame.day.to_numpy()
    vehicles = frame.vehicle.to_numpy()
    values, arrivals = np.asarray(scores, dtype=float), np.asarray(arrival_days)
    if (
        not len(days)
        or days.dtype.kind not in "iu"
        or np.any(days < 0)
        or values.shape != days.shape
        or arrivals.shape != days.shape
        or arrivals.dtype.kind not in "iu"
        or not np.isfinite(values).all()
        or np.any(arrivals < days)
        or frame[["day", "vehicle"]].duplicated().any()
        or capacity < 0
        or max_age < 0
    ):
        raise ValueError(
            "Require unique vehicle-days, finite scores, and valid delivery and review limits."
        )

    tie = pd.util.hash_pandas_object(frame[["day", "vehicle"]], index=False).to_numpy()
    priority = np.lexsort((vehicles, tie, -values))
    reviewed = np.full(len(days), -1, dtype=np.int64)
    for day in range(int(days.min()), int(days.max()) + 1):
        eligible = (arrivals <= day) & (days >= day - max_age) & (reviewed == -1)
        candidates = priority[eligible[priority]]
        if fresh_first:
            fresh = days[candidates] == day
            candidates = np.concatenate((candidates[fresh], candidates[~fresh]))
        reviewed[candidates[:capacity]] = day
    return reviewed


def simulated_deliveries(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, list[int]]:
    """Apply independent one- and two-day delays plus two days of batch disruption."""
    days, vehicles = frame.day.to_numpy(), frame.vehicle.to_numpy()
    order = np.lexsort((vehicles, days))
    rng = np.random.default_rng([seed, 908])
    lag = np.empty(len(days), dtype=np.int64)
    lag[order] = rng.choice(len(BASE_DELAY_PROBABILITIES), len(days), p=BASE_DELAY_PROBABILITIES)
    outage_from = int(days.min()) + (int(days.max()) - int(days.min())) // 3
    outage = list(range(outage_from, min(outage_from + 2, int(days.max()) + 1)))
    affected = np.isin(days, outage)
    lag[affected] = np.maximum(lag[affected], 1)
    return days + lag, outage


def review_outcomes(
    days: np.ndarray, labels: np.ndarray, reviewed: np.ndarray, capacity: int
) -> dict:
    same_day = reviewed == days
    later = reviewed > days
    served = same_day | later
    total_events = int(labels.sum())
    on_day_events = int(labels[same_day].sum())
    workload = np.unique(reviewed[served], return_counts=True)[1]
    return {
        "reviewed_on_score_day": int(same_day.sum()),
        "reviewed_later": int(later.sum()),
        "event_rows_reviewed_on_score_day": on_day_events,
        "event_rows_reviewed_later": int(labels[later].sum()),
        "on_score_day_event_recall": on_day_events / total_events if total_events else None,
        "peak_reviews_in_a_day": int(workload.max()) if len(workload) else 0,
        "unused_slots": int(capacity * (days.max() - days.min() + 1) - served.sum()),
    }


def evaluate_arrival_replay(
    test: pd.DataFrame, score_by_model: dict[str, np.ndarray], capacity: int, seed: int
) -> dict:
    days, labels = test.day.to_numpy(), test.target.to_numpy()
    arrivals, outage = simulated_deliveries(test, seed)
    results = {}
    for model, scores in score_by_model.items():
        selected = daily_queue_mask(test, scores, capacity)
        full_delivery = np.where(selected, days, -1)
        same_day = replay_review_days(test, scores, arrivals, capacity)
        ranking = replay_review_days(test, scores, arrivals, capacity, max_age=1)
        fresh = replay_review_days(test, scores, arrivals, capacity, max_age=1, fresh_first=True)
        results[model] = {
            "all_scores_on_time_reference": review_outcomes(days, labels, full_delivery, capacity),
            "expire_after_score_day": review_outcomes(days, labels, same_day, capacity),
            "one_day_backlog_by_score": review_outcomes(days, labels, ranking, capacity),
            "fresh_first_with_one_day_backlog": review_outcomes(days, labels, fresh, capacity),
        }
    return {
        "rows": len(test),
        "events": int(labels.sum()),
        "late_scores": int((arrivals > days).sum()),
        "scores_arriving_after_replay": int((arrivals > days.max()).sum()),
        "event_rows_with_on_time_scores": int(labels[arrivals == days].sum()),
        "simulated_disruption_days": outage,
        "base_delay_probabilities_for_days_0_1_2": BASE_DELAY_PROBABILITIES,
        "models": results,
    }

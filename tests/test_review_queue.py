import numpy as np
import pandas as pd

from review_queue import daily_queue_mask, summarize_reviews


def test_capacity_applies_within_each_day_and_follows_score_order():
    frame = pd.DataFrame(
        {"day": [0, 1, 0, 2, 1], "vehicle": [10, 10, 20, 10, 20]},
        index=[5, 2, 8, 3, 9],
    )
    scores = np.array([0.9, 0.1, 0.8, 0.0, 0.7])
    selected = daily_queue_mask(frame, scores, capacity=1)
    assert selected.tolist() == [True, False, False, True, True]
    assert daily_queue_mask(frame, scores, capacity=3).all()
    assert not daily_queue_mask(frame, scores, capacity=0).any()


def test_tie_resolution_is_independent_of_row_order_and_labels():
    frame = pd.DataFrame({"day": [2, 1, 2, 1], "vehicle": [30, 20, 10, 30], "target": [1, 0, 0, 1]})
    reversed_frame = frame.iloc[::-1].assign(target=0)
    selected = daily_queue_mask(frame, np.ones(4), capacity=1)
    reversed_selection = daily_queue_mask(reversed_frame, np.ones(4), capacity=1)
    np.testing.assert_equal(selected, reversed_selection[::-1])


def test_queue_reports_staffing_peak_and_events_captured():
    result = summarize_reviews(
        np.array([0, 1, 0, 1]), np.array([True, True, False, False]), np.array([0, 0, 1, 1])
    )
    assert result == {
        "reviewed": 2,
        "events_captured": 1,
        "review_rate": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "peak_daily_reviews": 2,
    }

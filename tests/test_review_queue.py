import numpy as np
import pandas as pd
import pytest

from queue_arrivals import replay_review_days, review_outcomes, simulated_deliveries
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


def test_late_scores_compete_only_after_delivery_and_consume_the_same_slots():
    frame = pd.DataFrame({"day": [10, 10, 11, 12], "vehicle": [1, 2, 3, 4]})
    scores = np.array([0.9, 0.6, 0.7, 0.5])
    arrivals = np.array([11, 10, 11, 12])
    same_day = replay_review_days(frame, scores, arrivals, 1)
    by_score = replay_review_days(frame, scores, arrivals, 1, max_age=1)
    fresh_first = replay_review_days(frame, scores, arrivals, 1, max_age=1, fresh_first=True)
    assert same_day.tolist() == [-1, 10, 11, 12]
    assert by_score.tolist() == [11, 10, 12, -1]
    assert fresh_first.tolist() == [-1, 10, 11, 12]
    assert np.all(by_score[by_score >= 0] >= arrivals[by_score >= 0])
    stats = review_outcomes(frame.day.to_numpy(), np.array([1, 0, 1, 0]), by_score, 1)
    assert stats["event_rows_reviewed_on_score_day"] == 0
    assert stats["event_rows_reviewed_later"] == 2
    assert stats["peak_reviews_in_a_day"] == 1


def test_fresh_first_uses_a_spare_slot_for_the_previous_day():
    frame = pd.DataFrame({"day": [10, 11, 12], "vehicle": [1, 2, 3]})
    records = replay_review_days(
        frame, np.array([0.9, 0.8, 0.7]), np.array([11, 12, 12]), 1, max_age=1, fresh_first=True
    )
    assert records.tolist() == [11, -1, 12]


def test_on_time_replay_has_the_same_priority_as_the_existing_queue():
    frame = pd.DataFrame({"day": [12, 10, 10, 12], "vehicle": [2, 1, 3, 4]})
    scores = np.ones(4)
    days = frame.day.to_numpy()
    assert np.array_equal(
        replay_review_days(frame, scores, days, 1) >= 0, daily_queue_mask(frame, scores, 1)
    )
    first, _ = simulated_deliveries(frame, 42)
    reverse, _ = simulated_deliveries(frame.iloc[::-1], 42)
    assert np.array_equal(first, reverse[::-1])
    with pytest.raises(ValueError, match="valid delivery"):
        replay_review_days(frame, scores, days - 1, 1)

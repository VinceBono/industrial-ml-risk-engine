from pathlib import Path

import pytest

from replay_score_log import replay_log

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "score-log.csv"


def test_log_replay_respects_cutoff_sites_and_missing_labels():
    report = replay_log(SAMPLE, timezone="America/New_York", capacity=1)
    a, b = report["sites"]
    assert a["scores_delivered_after_score_day_cutoff"] == 2
    assert a["scores_delivered_after_replay"] == 1
    assert b["scores_delivered_after_score_day_cutoff"] == 0
    assert b["known_outcome_rows"] == 2
    assert a["known_positive_outcomes"] == 2
    assert a["observed_reviews"]["peak_reviews_in_a_day"] == 2
    assert a["policies"]["expire_after_score_day"]["event_rows_reviewed_on_score_day"] == 1
    assert a["policies"]["one_day_backlog_by_score"]["event_rows_reviewed_later"] == 2
    assert all(
        policy["peak_reviews_in_a_day"] <= 1
        for site in report["sites"]
        for policy in site["policies"].values()
    )


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ("yard,v1,2026-06-01T13:00:00,2026-06-01T14:00:00Z,0.7", "explicit UTC offset"),
        ("yard,v1,2026-06-01T13:00:00Z,2026-06-01T12:00:00Z,0.7", "chronological"),
        ("yard,v1,2026-06-01T13:00:00Z,2026-06-01T14:00:00Z,nan", "score must be in"),
        ("yard,v1,2026-06-01T13:00:00Z,2026-06-01T14:00:00Z,1,extra", "Column count"),
    ],
)
def test_log_rejects_invalid_chronology_and_values(tmp_path, row, error):
    path = tmp_path / "log.csv"
    path.write_text("site_id,vehicle_id,scored_at,available_at,score\n" + row + "\n")
    with pytest.raises(ValueError, match=error):
        replay_log(path)


def test_log_rejects_a_cutoff_in_the_daylight_saving_gap(tmp_path):
    from datetime import time

    path = tmp_path / "log.csv"
    path.write_text(
        "site_id,vehicle_id,scored_at,available_at,score\n"
        "yard,v1,2026-03-08T05:00:00Z,2026-03-08T06:00:00Z,0.4\n"
    )
    with pytest.raises(ValueError, match="ambiguous or nonexistent"):
        replay_log(path, timezone="America/New_York", cutoff=time(2, 30))

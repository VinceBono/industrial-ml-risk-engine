import numpy as np

from advanced import log_odds


def test_log_odds_finite_and_monotonic():
    result = log_odds(np.array([0, 0.5, 1])).ravel()
    assert np.isfinite(result).all()
    assert result[1] == 0
    assert np.all(np.diff(result) > 0)

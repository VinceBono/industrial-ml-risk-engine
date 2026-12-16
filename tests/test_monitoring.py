import numpy as np
import pytest

from monitoring import distribution_shift


def test_distance_detects_shift_from_a_constant_reference():
    reference = np.ones(100)
    assert distribution_shift(reference, reference)["jensen_shannon_distance"] == 0.0
    result = distribution_shift(reference, np.full(20, 2.0))
    assert result["jensen_shannon_distance"] == pytest.approx(1.0)
    assert result["outside_reference_range_rate"] == 1.0


@pytest.mark.parametrize("current", [np.array([]), np.array([np.inf]), np.array([[0, 1]])])
def test_invalid_monitoring_batch(current):
    with pytest.raises(ValueError, match="finite one-dimensional samples"):
        distribution_shift(np.array([1.0]), current)

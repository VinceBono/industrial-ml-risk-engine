"""Batch drift diagnostics using fixed bins from a historical reference."""

import numpy as np
from scipy.spatial.distance import jensenshannon


def distribution_shift(reference: np.ndarray, current: np.ndarray) -> dict[str, float]:
    """Compare finite samples without learning bin boundaries from the new batch."""
    reference, current = np.asarray(reference), np.asarray(current)
    if any(
        part.ndim != 1 or not part.size or not np.isfinite(part).all()
        for part in (reference, current)
    ):
        raise ValueError("Drift comparison requires two nonempty, finite one-dimensional samples.")
    minimum, maximum = float(reference.min()), float(reference.max())
    # Include bins for both tails even when the reference is constant.
    cuts = np.unique(
        np.r_[
            minimum, np.quantile(reference, np.arange(0.1, 1.0, 0.1)), np.nextafter(maximum, np.inf)
        ]
    )
    reference_counts = np.bincount(
        np.searchsorted(cuts, reference, side="right"), minlength=len(cuts) + 1
    )
    current_counts = np.bincount(
        np.searchsorted(cuts, current, side="right"), minlength=len(cuts) + 1
    )
    return {
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean()),
        "jensen_shannon_distance": float(jensenshannon(reference_counts, current_counts, base=2)),
        "outside_reference_range_rate": float(np.mean((current < minimum) | (current > maximum))),
    }

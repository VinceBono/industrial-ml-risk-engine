import pandas as pd

from risk_engine import FEATURES, TARGET, generate, split


def test_reproducible():
    pd.testing.assert_frame_equal(generate(100), generate(100))


def test_temporal_split():
    a, b = split(generate(1000))
    assert a.timestamp.max() + pd.Timedelta(hours=24) < b.timestamp.min()


def test_features():
    df = generate(100)
    assert TARGET not in FEATURES
    assert not df[FEATURES].isna().any().any()
    assert set(df[TARGET]).issubset({0, 1})

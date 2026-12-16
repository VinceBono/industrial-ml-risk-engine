from longitudinal import FEATURES, partitions, simulate


def test_temporal_embargo():
    a, b, c = partitions(simulate(days=90, vehicles=10))
    assert a.day.max() + 1 < b.day.min()
    assert b.day.max() + 1 < c.day.min()
    assert "target" not in FEATURES


def test_history():
    df = simulate(days=30, vehicles=4)
    assert df.day.min() == 6
    assert df.day.max() == 28
    assert df[FEATURES].notna().all().all()

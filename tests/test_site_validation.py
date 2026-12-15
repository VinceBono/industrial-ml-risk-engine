from longitudinal import simulate
from site_validation import split_site_time


def test_site_and_time_are_disjoint():
    train, test = split_site_time(simulate(days=60, vehicles=12), 2)
    assert 2 not in train.site.unique()
    assert set(test.site.unique()) == {2}
    assert train.day.max() + 1 < test.day.min()

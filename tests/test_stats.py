import math

import numpy as np

from sage_reeval.stats import bootstrap_ratio, mean_sem, paired_bootstrap_diff, seed_averaged


def test_bootstrap_ratio_weights_by_denominator():
    num = np.array([1, 0, 3])
    den = np.array([1, 1, 4])
    est = bootstrap_ratio(num, den, n_boot=2000)
    assert math.isclose(est.value, 4 / 6)
    assert est.lo <= est.value <= est.hi
    assert est.n_items == 3


def test_bootstrap_interval_shrinks_with_more_items():
    rng = np.random.default_rng(1)
    small = rng.integers(0, 2, 50)
    large = rng.integers(0, 2, 5000)
    w_small = bootstrap_ratio(small, np.ones(50), n_boot=2000)
    w_large = bootstrap_ratio(large, np.ones(5000), n_boot=2000)
    assert (w_large.hi - w_large.lo) < (w_small.hi - w_small.lo)


def test_paired_difference():
    a = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1] * 10)
    b = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0] * 10)
    ones = np.ones_like(a)
    d = paired_bootstrap_diff(a, ones, b, ones, n_boot=4000)
    assert math.isclose(d.diff, 0.9 - 0.4)
    assert d.lo > 0 and d.p_value < 0.01

    same = paired_bootstrap_diff(a, ones, a, ones, n_boot=500)
    assert same.diff == 0 and same.lo == 0 and same.hi == 0


def test_mean_sem():
    assert mean_sem([0.5]) [0] == 0.5 and math.isnan(mean_sem([0.5])[1])
    mean, sem = mean_sem([0.4, 0.5, 0.6])
    assert math.isclose(mean, 0.5) and math.isclose(sem, 0.1 / math.sqrt(3))


def test_seed_averaged_keeps_common_items_in_natural_order():
    per_seed = {
        0: {"10": (1, 1), "2": (0, 1), "x": (1, 1)},
        1: {"10": (0, 1), "2": (0, 1)},
    }
    ids, num, den = seed_averaged(per_seed)
    assert ids == ["2", "10"]
    assert num.tolist() == [0.0, 0.5] and den.tolist() == [1.0, 1.0]

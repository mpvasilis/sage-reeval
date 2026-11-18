"""Uncertainty for benchmark scores.

Every benchmark reports, per item, a numerator and a denominator for each
metric: (1, 1) for a solved prompt, (3, 5) for a SciCode problem with three of
five sub-steps passing. Scores are ratios of sums, so a problem with many
sub-steps weighs more, exactly as in the official SciCode number.

Two sources of noise are reported separately:

* seed noise: the spread of the score across sampling seeds (mean and SEM);
* item noise: how much the score would move on a different draw of test
  items, from a bootstrap over items with each item's numerator averaged
  over seeds. Resampling whole items keeps correlated sub-steps together.

Model comparisons use a paired bootstrap on the items both models answered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Estimate:
    value: float
    lo: float
    hi: float
    n_items: int

    def fmt(self, scale: float = 100.0, digits: int = 1) -> str:
        return (
            f"{self.value * scale:.{digits}f} "
            f"[{self.lo * scale:.{digits}f}, {self.hi * scale:.{digits}f}]"
        )


@dataclass
class Difference:
    diff: float
    lo: float
    hi: float
    p_value: float
    n_items: int


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    total = float(np.sum(den))
    return float(np.sum(num)) / total if total > 0 else float("nan")


def _boot_indices(n: int, n_boot: int, rng_seed: int) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ratio(
    num: np.ndarray,
    den: np.ndarray,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> Estimate:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    n = len(num)
    if n == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), 0)
    idx = _boot_indices(n, n_boot, rng_seed)
    boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return Estimate(ratio(num, den), float(lo), float(hi), n)


def paired_bootstrap_diff(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> Difference:
    """Score(A) - Score(B) on the same items, with a two-sided bootstrap p-value."""
    arrays = [np.asarray(x, dtype=float) for x in (num_a, den_a, num_b, den_b)]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("paired arrays must have equal length")
    if n == 0:
        return Difference(float("nan"), float("nan"), float("nan"), float("nan"), 0)
    na, da, nb, db = arrays
    idx = _boot_indices(n, n_boot, rng_seed)
    boot = na[idx].sum(1) / da[idx].sum(1) - nb[idx].sum(1) / db[idx].sum(1)
    point = ratio(na, da) - ratio(nb, db)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    # Share of resamples on the far side of zero, doubled for a two-sided test.
    p = 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return Difference(point, float(lo), float(hi), min(1.0, p), n)


def mean_sem(values: list[float]) -> tuple[float, float]:
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan")
    mean = float(np.mean(vals))
    if len(vals) < 2:
        return mean, float("nan")
    return mean, float(np.std(vals, ddof=1) / math.sqrt(len(vals)))


def seed_averaged(
    per_seed: dict[int, dict[str, tuple[float, float]]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Average each item's numerator over seeds, keeping only items every seed scored.

    ``per_seed`` maps seed -> item id -> (num, den). Returns ids, num, den.
    """
    if not per_seed:
        return [], np.array([]), np.array([])
    common = set.intersection(*(set(m) for m in per_seed.values()))
    ids = sorted(common, key=_natural_key)
    num = np.array([np.mean([per_seed[s][i][0] for s in per_seed]) for i in ids])
    den = np.array([np.mean([per_seed[s][i][1] for s in per_seed]) for i in ids])
    return ids, num, den


def _natural_key(s: str) -> tuple:
    """Sort "2" before "10" while tolerating ids that are not numbers."""
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t) for t in s.replace(".", " ").split())

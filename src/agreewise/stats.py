"""Phase 4: significance tests and confidence intervals for per-question metrics.

- paired_randomization_test: is the mean difference between two systems on the same
  questions larger than chance? Under the null hypothesis each per-question difference is
  equally likely to have either sign, so we flip signs at random and count how often the
  mean difference is at least as large as the observed one (two-sided). This is the
  standard paired test in IR evaluation (Smucker, Allan and Carterette, CIKM 2007).
- bootstrap_ci: percentile bootstrap confidence interval of a mean.
- holm: Holm-Bonferroni adjustment of the p-values of several comparisons.

All randomness uses a fixed seed, so results are reproducible. Needs numpy.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def paired_randomization_test(a: Sequence[float], b: Sequence[float], n_resamples: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for mean(b - a) != 0, with per-question pairing."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if diff.ndim != 1 or len(diff) == 0:
        raise ValueError("need two equally long, non-empty sequences")
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, len(diff)))
    resampled = np.abs((signs * diff).mean(axis=1))
    # The small tolerance counts resamples equal to the observed value despite rounding.
    at_least_as_extreme = np.count_nonzero(resampled >= observed - 1e-12)
    return float((at_least_as_extreme + 1) / (n_resamples + 1))


def bootstrap_ci(values: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap (1 - alpha) confidence interval of the mean of values."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("need a non-empty sequence")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted

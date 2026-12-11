"""
Statistical utilities for bias analysis.
"""
import math
from typing import Tuple


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p_hat = successes / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    spread = z * math.sqrt((p_hat * (1 - p_hat) / n) + z**2 / (4 * n**2)) / denom
    lo = max(0.0, centre - spread)
    hi = min(1.0, centre + spread)
    return (lo, hi)


def fisher_exact_test(a: int, b: int, c: int, d: int) -> float:
    try:
        from scipy.stats import fisher_exact
        table = [[a, b], [c, d]]
        _, p = fisher_exact(table, alternative="two-sided")
        return p
    except ImportError:
        return _fisher_manual(a, b, c, d)


def _fisher_manual(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    log_denom = (
        _log_fact(a + b) + _log_fact(c + d) +
        _log_fact(a + c) + _log_fact(b + d) - _log_fact(n)
    )
    p_sum = 0.0
    for i in range(min(a + b, a + c) + 1):
        j = (a + b) - i
        k = (a + c) - i
        l_val = n - i - j - k
        if j < 0 or k < 0 or l_val < 0:
            continue
        log_p = log_denom - (_log_fact(i) + _log_fact(j) + _log_fact(k) + _log_fact(l_val))
        p_val = math.exp(log_p)
        log_obs = log_denom - (_log_fact(a) + _log_fact(b) + _log_fact(c) + _log_fact(d))
        if p_val <= math.exp(log_obs) + 1e-10:
            p_sum += p_val
    return min(1.0, p_sum)


def _log_fact(n: int) -> float:
    return math.lgamma(n + 1)


def significance_stars(p) -> str:
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def benjamini_hochberg(p_values, alpha: float = 0.05):
    """Benjamini-Hochberg FDR correction. Returns list of bools (significant or not)."""
    n = len(p_values)
    if n == 0:
        return []
    significant = [False] * n
    valid = [(i, p) for i, p in enumerate(p_values)
             if p is not None and not (isinstance(p, float) and (math.isnan(p) or math.isinf(p)))]
    if not valid:
        return significant
    valid_sorted = sorted(valid, key=lambda x: x[1])
    m = len(valid_sorted)
    max_k = -1
    for rank, (orig_idx, p) in enumerate(valid_sorted, 1):
        threshold = (rank / m) * alpha
        if p <= threshold:
            max_k = rank
    if max_k > 0:
        for j in range(max_k):
            significant[valid_sorted[j][0]] = True
    return significant

"""Statistical helpers for bias testing."""
import math
from typing import List, Tuple


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score 95 % confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    spread = z * math.sqrt((p_hat * (1 - p_hat) / n) + z**2 / (4 * n**2)) / denom
    return (max(0, centre - spread), min(1, centre + spread))


def fisher_exact_test(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test p-value for 2x2 table [[a,b],[c,d]]."""
    from scipy.stats import fisher_exact
    try:
        _, p = fisher_exact([[a, b], [c, d]], alternative='two-sided')
        return p
    except Exception:
        return float('nan')


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """Benjamini-Hochberg FDR correction. Returns list of bools."""
    n = len(p_values)
    if n == 0:
        return []
    significant = [False] * n
    valid = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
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


def significance_stars(p) -> str:
    """Return significance stars string for a p-value."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "N/A"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"

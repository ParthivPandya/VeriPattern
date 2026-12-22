"""Statistical building blocks for drift detection. Pure Python; SciPy is used only for the chi-square tail probability.

Each function documents its assumptions. None of them proves that a change matters in practice: effect sizes, not
p-values, drive severity in :mod:`veripattern.monitoring.drift`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def js_divergence(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence in bits, bounded to [0, 1]. Keys missing from one side count as probability 0.

    Inputs are normalised, so they need not sum to exactly 1. Returns 0.0 if either distribution is empty.
    """
    sp, sq = sum(p.values()), sum(q.values())
    if sp <= 0 or sq <= 0:
        return 0.0
    keys = set(p) | set(q)
    total = 0.0
    for k in keys:
        a, b = p.get(k, 0.0) / sp, q.get(k, 0.0) / sq
        m = (a + b) / 2
        if a > 0:
            total += 0.5 * a * math.log2(a / m)
        if b > 0:
            total += 0.5 * b * math.log2(b / m)
    return min(max(total, 0.0), 1.0)


def psi(expected: Sequence[float], actual: Sequence[float], eps: float = 1e-4) -> float:
    """Population Stability Index over matching bins: sum((a - e) * ln(a / e)).

    Zero proportions are floored at ``eps`` so empty bins do not produce infinities. Conventional (not universal)
    reading: < 0.1 small, 0.1-0.25 moderate, > 0.25 large shift.
    """
    if len(expected) != len(actual) or not expected:
        raise ValueError("PSI needs two bin-proportion lists of equal, non-zero length.")
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e, a = max(e, eps), max(a, eps)
        total += (a - e) * math.log(a / e)
    return total


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for a difference between two proportions: 2*asin(sqrt(p1)) - 2*asin(sqrt(p2))."""
    return 2 * math.asin(math.sqrt(min(max(p1, 0.0), 1.0))) - 2 * math.asin(math.sqrt(min(max(p2, 0.0), 1.0)))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def two_proportion_z(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Pooled two-proportion z-test (two-sided). Returns ``(z, p)``; ``(0, 1)`` when the test is undefined.

    Assumes independent samples and adequate counts; callers should require a minimum sample size.
    """
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (x2 / n2 - x1 / n1) / se
    return z, min(1.0, 2 * norm_sf(abs(z)))


def chi_square_homogeneity(a: Mapping[str, float], b: Mapping[str, float], min_expected: float = 5.0) -> tuple[float, int, float] | None:
    """Chi-square test of homogeneity on two count tables. Returns ``(statistic, dof, p)`` or ``None`` when invalid.

    Invalid means: fewer than two categories, or any expected cell count below ``min_expected`` (the usual validity rule).
    """
    keys = sorted(set(a) | set(b))
    if len(keys) < 2:
        return None
    na, nb = sum(a.values()), sum(b.values())
    if na <= 0 or nb <= 0:
        return None
    stat = 0.0
    for k in keys:
        ca, cb = a.get(k, 0.0), b.get(k, 0.0)
        tot = ca + cb
        ea, eb = tot * na / (na + nb), tot * nb / (na + nb)
        if ea < min_expected or eb < min_expected:
            return None
        stat += (ca - ea) ** 2 / ea + (cb - eb) ** 2 / eb
    dof = len(keys) - 1
    from scipy.stats import chi2

    return stat, dof, float(chi2.sf(stat, dof))


def bh_adjust(pvalues: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjusted p-values (false-discovery-rate control); ``None`` entries are passed through."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    out: list[float | None] = [None] * len(pvalues)
    if not m:
        return out
    ordered = sorted(idx, key=lambda i: pvalues[i])  # type: ignore[arg-type,return-value]
    running = 1.0
    for rank, i in reversed(list(enumerate(ordered, 1))):
        running = min(running, pvalues[i] * m / rank)  # type: ignore[operator]
        out[i] = running
    return out


def _points(quantiles: Mapping[float, float]) -> list[tuple[float, float]]:
    """(value, cumulative probability) pairs with ties collapsed to their highest probability."""
    best: dict[float, float] = {}
    for p, v in quantiles.items():
        best[v] = max(best.get(v, 0.0), p)
    return sorted(best.items())


def cdf_from_quantiles(quantiles: Mapping[float, float], x: float) -> float:
    """Piece-wise linear CDF estimate from a quantile sketch ``{probability: value}``. Approximate by construction."""
    pts = _points(quantiles)
    if not pts:
        return 0.0
    if x < pts[0][0]:
        return 0.0
    if x >= pts[-1][0]:
        return 1.0 if pts[-1][1] >= 0.999 else pts[-1][1]
    lo = 0
    for i in range(len(pts) - 1):
        if pts[i][0] <= x < pts[i + 1][0]:
            lo = i
            break
    (v0, p0), (v1, p1) = pts[lo], pts[lo + 1]
    return p0 + (x - v0) / (v1 - v0) * (p1 - p0)


def psi_from_sketches(base: Mapping[float, float], current: Mapping[float, float], bins: int = 10) -> float | None:
    """PSI using the baseline's own quantile bin edges; current proportions are read from its quantile sketch.

    Approximate: both sides are summaries. Returns ``None`` if the baseline is (nearly) constant.
    """
    edges = [base[k] for k in sorted(base) if 0 < k < 1 and abs(k * bins - round(k * bins)) < 1e-9]
    edges = sorted(set(edges))
    if len(edges) < 2:
        return None
    expected, actual = [], []
    prev_b = prev_c = 0.0
    for edge in edges:
        cb, cc = cdf_from_quantiles(base, edge), cdf_from_quantiles(current, edge)
        expected.append(max(cb - prev_b, 0.0))
        actual.append(max(cc - prev_c, 0.0))
        prev_b, prev_c = cb, cc
    expected.append(max(1.0 - prev_b, 0.0))
    actual.append(max(1.0 - prev_c, 0.0))
    return psi(expected, actual)


def wasserstein_from_sketches(base: Mapping[float, float], current: Mapping[float, float]) -> float | None:
    """Mean absolute difference of matching quantiles (an approximation of the 1-Wasserstein distance)."""
    common = sorted(set(base) & set(current))
    if len(common) < 3:
        return None
    return sum(abs(base[k] - current[k]) for k in common) / len(common)


def ks_from_sketches(base: Mapping[float, float], current: Mapping[float, float]) -> float | None:
    """Approximate two-sample KS statistic evaluated at every sketch point of both sides."""
    xs = sorted({*base.values(), *current.values()})
    if len(xs) < 2:
        return None
    return max(abs(cdf_from_quantiles(base, x) - cdf_from_quantiles(current, x)) for x in xs)


def ks_pvalue(d: float, n1: int, n2: int) -> float:
    """Asymptotic two-sample KS p-value (leading term). Conservative for small samples; use with sketch-based ``d`` only
    as an indication."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    en = math.sqrt(n1 * n2 / (n1 + n2))
    return min(1.0, max(0.0, 2 * math.exp(-2 * (en * d) ** 2)))

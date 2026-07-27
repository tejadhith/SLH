"""Black-box skew statistics — proportion tests, effect sizes, CIs, FDR.

The rigor bar for a defensible skew claim: report effect sizes + Wilson CIs
alongside p-values, and correct across the family of tests with Benjamini-Hochberg.
"""
from __future__ import annotations

import math

from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint, proportions_ztest


def two_prop_z(x1, n1, x2, n2):
    """Two-proportion z-test for H0: p1 == p2. Returns (z, p)."""
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    z, p = proportions_ztest([x1, x2], [n1, n2])
    return float(z), float(p)


def cohen_h(p1, p2):
    """Effect size for the difference between two proportions."""
    return abs(2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2)))


def wilson(x, n):
    """Wilson 95% CI for a proportion (reliable near 0/1)."""
    if n == 0:
        return (0.0, 0.0)
    lo, hi = proportion_confint(x, n, method="wilson")
    return float(lo), float(hi)


def fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg FDR. Returns (rejected: list[bool], qvals: list[float])."""
    if not pvals:
        return [], []
    rej, q, *_ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    return list(rej), list(q)

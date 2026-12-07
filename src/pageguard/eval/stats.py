"""Significance. Primary: cluster bootstrap (positives resampled by injection id, negatives by
domain), because one injection appears on several pages and one domain contributes several
pages. DeLong (paired AUROC) and McNemar (paired decisions) are supporting results only: they
assume independent pages."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

from pageguard.eval.metrics import TARGET_FPR, auc, rates, threshold_at_fpr

Stat = Callable[[np.ndarray, np.ndarray], float]


def _cluster_index(clusters: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    draw = rng.integers(len(uniq), size=len(uniq))
    return np.concatenate([members[i] for i in draw])


def cluster_bootstrap(
    pos_scores: dict[str, np.ndarray],
    neg_scores: dict[str, np.ndarray],
    pos_clusters: np.ndarray,
    neg_clusters: np.ndarray,
    stat: Stat,
    b: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap distribution of `stat(pos, neg)` for every model on shared resamples."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(b):
        pi = _cluster_index(pos_clusters, rng)
        ni = _cluster_index(neg_clusters, rng)
        rows.append({m: stat(pos_scores[m][pi], neg_scores[m][ni]) for m in pos_scores})
    return pd.DataFrame(rows)


def ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.nanquantile(x, a)), float(np.nanquantile(x, 1 - a))


def tpr_at_fixed(t: float) -> Stat:
    return lambda pos, neg: rates(pos, neg, t)[0]


def tpr_at_test_fpr(pos: np.ndarray, neg: np.ndarray) -> float:
    return rates(pos, neg, threshold_at_fpr(neg, TARGET_FPR))[0]


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    return auc(pos, neg)


def pauc10(pos: np.ndarray, neg: np.ndarray) -> float:
    return auc(pos, neg, max_fpr=0.1)


# ----------------------------------------------------------------------- supporting tests


def _placements(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v10 = np.array([(np.sum(p > neg) + 0.5 * np.sum(p == neg)) / len(neg) for p in pos])
    v01 = np.array([(np.sum(pos > n) + 0.5 * np.sum(pos == n)) / len(pos) for n in neg])
    return v10, v01


def delong(
    pos_a: np.ndarray, neg_a: np.ndarray, pos_b: np.ndarray, neg_b: np.ndarray
) -> tuple[float, float]:
    """Paired DeLong test on the same pages: (AUC_a - AUC_b, two-sided p)."""
    a10, a01 = _placements(pos_a, neg_a)
    b10, b01 = _placements(pos_b, neg_b)
    s10 = np.cov(np.vstack([a10, b10]))
    s01 = np.cov(np.vstack([a01, b01]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(a10) + (
        s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]
    ) / len(a01)
    diff = a10.mean() - b10.mean()
    if var <= 0:
        return float(diff), 1.0
    z = diff / np.sqrt(var)
    return float(diff), float(2 * stats.norm.sf(abs(z)))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar on paired correctness: (a-only correct, b-only correct, p)."""
    n01 = int(np.sum(correct_a & ~correct_b))
    n10 = int(np.sum(~correct_a & correct_b))
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(n01, n, 0.5).pvalue)
    return n01, n10, p

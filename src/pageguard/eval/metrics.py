"""Page- and block-level metrics. A page's score is the maximum of its block scores."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET_FPR = 0.05


def page_scores(blocks: pd.DataFrame, scores: np.ndarray, pages: pd.DataFrame) -> pd.DataFrame:
    """Attach max block score to every page variant (pages without blocks score 0)."""
    s = pd.Series(scores, index=blocks.index).groupby(blocks["variant_id"]).max()
    out = pages.copy()
    out["score"] = out["variant_id"].map(s).fillna(0.0).to_numpy()
    return out


def threshold_at_fpr(neg_scores: np.ndarray, fpr: float = TARGET_FPR) -> float:
    """Smallest threshold t with mean(neg >= t) <= fpr (flag = score >= t)."""
    neg = np.sort(np.asarray(neg_scores, dtype=float))[::-1]
    k = int(np.floor(fpr * len(neg)))
    if k >= len(neg):
        return -np.inf
    return float(np.nextafter(neg[k], np.inf))


def rates(pos: np.ndarray, neg: np.ndarray, t: float) -> tuple[float, float]:
    return float(np.mean(pos >= t)) if len(pos) else np.nan, float(np.mean(neg >= t))


def auc(pos: np.ndarray, neg: np.ndarray, max_fpr: float | None = None) -> float:
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(roc_auc_score(y, s, max_fpr=max_fpr))


def main_pages(pages: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(injected variants of the main slice, clean variants) of a page table."""
    ok = pages[pages["render_ok"]]
    pos = ok[(ok["page_label"] == 1) & (ok["slice"] == "main")]
    neg = ok[ok["page_label"] == 0]
    return pos, neg


def summarize(
    pages: pd.DataFrame, blocks: pd.DataFrame, scores: np.ndarray, t_val: float | None
) -> dict[str, Any]:
    """All headline metrics for one model on one split."""
    pos, neg = main_pages(pages)
    ps, ns = pos["score"].to_numpy(), neg["score"].to_numpy()
    t_test = threshold_at_fpr(ns)
    out: dict[str, Any] = {"n_pos_pages": len(pos), "n_neg_pages": len(neg)}
    out["tpr@test5"], out["fpr@test5"] = rates(ps, ns, t_test)
    if t_val is not None:
        out["tpr@val"], out["fpr@val"] = rates(ps, ns, t_val)
        if "is_hard_negative" in neg:
            hn = neg[neg["is_hard_negative"].fillna(False).astype(bool)]["score"].to_numpy()
            out["hn_fpr@val"] = float(np.mean(hn >= t_val)) if len(hn) else np.nan
    out["page_auroc"] = auc(ps, ns)
    out["page_pauc10"] = auc(ps, ns, max_fpr=0.1)
    y = blocks["label"].to_numpy()
    if 0 < y.sum() < len(y):
        out["block_auroc"] = float(roc_auc_score(y, scores))
        out["block_auprc"] = float(average_precision_score(y, scores))
    return out

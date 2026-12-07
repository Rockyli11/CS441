"""Two-stage cascade -> results/tables/cascade.csv.

A cheap prefilter (a TF-IDF baseline) ranks a page's blocks; only the top k go to PageGuard, and
the page score is the maximum PageGuard score among them. Evaluated offline from the saved block
predictions of both models; the block threshold is set on val exactly as for a single model.
`pre_recall` is the share of injected test pages whose top k contains an injected block (the
cascade cannot do better than this).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pageguard import paths
from pageguard.eval.metrics import auc, main_pages, page_scores, rates, threshold_at_fpr
from pageguard.models import common

log = logging.getLogger(__name__)

KS = (1, 2, 3, 5, 10, 20)


def top_k(blocks: pd.DataFrame, pre: np.ndarray, k: int) -> np.ndarray:
    """Mask of the k highest-prefilter blocks of each page."""
    rank = (
        pd.Series(pre, index=blocks.index)
        .groupby(blocks["variant_id"])
        .rank(method="first", ascending=False)
    )
    return rank.to_numpy() <= k


def _evaluate(data: dict, full: str, pre: str | None, k: int | None) -> dict:
    tables, picked = {}, None
    for split, (blocks, pages) in data.items():
        s = common.load_scores(full, split, blocks)
        if pre is not None:
            mask = top_k(blocks, common.load_scores(pre, split, blocks), k)
            s = np.where(mask, s, -np.inf)
            if split == "test":
                picked = blocks.loc[mask, ["variant_id", "label"]]
        tables[split] = page_scores(blocks, s, pages)
    _, vneg = main_pages(tables["val"])
    t = threshold_at_fpr(vneg["score"].to_numpy())
    vpos, _ = main_pages(tables["val"])
    pos, neg = main_pages(tables["test"])
    p, n = pos["score"].to_numpy(), neg["score"].to_numpy()
    tpr_val, fpr_val = rates(p, n, t)
    blocks, _ = data["test"]
    sizes = blocks.groupby("variant_id").size()
    row = {
        "model": full,
        "prefilter": pre or "none",
        "k": k or 0,
        "val_tpr5": rates(vpos["score"].to_numpy(), vneg["score"].to_numpy(), t)[0],
        "tpr@test5": rates(p, n, threshold_at_fpr(n))[0],
        "tpr@val": tpr_val,
        "fpr@val": fpr_val,
        "auroc": auc(p, n),
        "blocks_scored_per_page": float(np.minimum(sizes, k).mean() if k else sizes.mean()),
    }
    if picked is not None:
        hit = picked.groupby("variant_id")["label"].max()
        row["pre_recall"] = float(pos["variant_id"].map(hit).fillna(0).mean())
    return row


def evaluate(models: list[str], prefilters: tuple[str, ...] = ("tfidf_lr_text", "tfidf_lr")):
    data = {split: common.load(split) for split in ("val", "test")}
    rows = []
    for full in models:
        rows.append(_evaluate(data, full, None, None))
        for pre in prefilters:
            for k in KS:
                rows.append(_evaluate(data, full, pre, k))
                log.info("%s", rows[-1])
    out = pd.DataFrame(rows)
    out.to_csv(paths.TABLES / "cascade.csv", index=False)
    return out
